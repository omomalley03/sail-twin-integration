"""Physics agreement and input-gradient checks for the integration boundary."""
import sys
import json
from pathlib import Path
import unittest
import torch
from replay import ROOT, OpticsGeometry, build_system, phase_to_drive

sys.path.insert(0, str(ROOT / "sail-far-field/code/method"))
from physics import hologram_intensity_from_phase


class BridgeTests(unittest.TestCase):
    def test_encoding_preserves_phasor(self):
        phase = torch.linspace(-9, 9, 101)
        torch.testing.assert_close(torch.exp(1j * phase),
                                   torch.exp(2j * torch.pi * phase_to_drive(phase)))

    def test_matched_ideal_models(self):
        torch.manual_seed(4)
        for scale in [1, 2]:
            for shape in [(16, 16), (16, 24)]:
                phase = torch.randn(*shape)
                twin = build_system(OpticsGeometry(slm_pixels=shape, scale=scale, device="cpu"), {})
                actual = twin(phase_to_drive(phase))
                expected = hologram_intensity_from_phase(phase, eps=0, pad_factor=scale, apply_sinc=True)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    def test_combined_gradient_and_halo_update(self):
        from train_halo_twin import HALO, patchify, predict, mse, snapshot, assert_frozen
        cfg = json.loads(Path(__file__).with_name('experiment_01.json').read_text())
        torch.manual_seed(5)
        twin = build_system(OpticsGeometry(slm_pixels=(16, 16), scale=1, device='cpu'), cfg['imperfect'])
        before = snapshot(twin)
        # Interior bin values keep finite differences away from LUT knots.
        drive = (torch.randint(1, 8, (1, 16, 16)).float() / 10 + 0.05).requires_grad_()
        weights = torch.rand_like(drive)
        loss = (twin(drive) * weights).mean()
        loss.backward()
        direction = torch.randn_like(drive)
        direction = direction / direction.norm()
        analytic = (drive.grad * direction).sum()
        with torch.no_grad():
            numerical = ((twin(drive + 0.002 * direction) - twin(drive - 0.002 * direction)) * weights).mean() / 0.004
        torch.testing.assert_close(analytic, numerical, atol=2e-5, rtol=0.03)
        halo = HALO(H=16, W=16, p=8, d_model=32, nhead=4, num_layers=1, dim_feedforward=64)
        head_before = halo.head.weight.detach().clone()
        target = torch.rand(1, 16, 16)
        tokens = patchify(target, 8)
        optimizer = torch.optim.AdamW(halo.parameters(), lr=1e-4)
        for _ in range(2):
            optimizer.zero_grad()
            _, command, _ = predict(halo, tokens, 16)
            mse(twin(command), target).backward()
            self.assertTrue(torch.isfinite(halo.head.weight.grad).all())
            self.assertGreater(float(halo.head.weight.grad.norm()), 0)
            optimizer.step()
        self.assertFalse(torch.equal(head_before, halo.head.weight))
        assert_frozen(twin, before)

    def test_summary_handles_failed_five_seed_criterion(self):
        from train_halo_twin import summarize
        metrics = {key: {'mse': 1.0, 'sampled_intensity_sum': 1.0} for key in
                   ['imperfect_continuous', 'imperfect_256', 'imperfect_1024', 'imperfect_tiles8']}
        result = summarize({str(i): {'ideal_trained': metrics, 'twin_trained': metrics} for i in range(5)})
        self.assertFalse(result['five_seed_engineering_criterion_met'])
        json.dumps(result, allow_nan=False)

    def test_frozen_twin_has_correct_input_gradient(self):
        torch.manual_seed(2)
        twin = build_system(OpticsGeometry(slm_pixels=(16, 16), scale=2, device="cpu"),
                            {"active": {"lut": True}, "model": {"lut_init_scale": 5.7}})
        drive = (0.1 + 0.8 * torch.rand(16, 16)).requires_grad_()
        weights = torch.rand(1, 32, 32)
        loss = (twin(drive) * weights).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(drive.grad).all())
        self.assertGreater(float(drive.grad.abs().max()), 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in twin.parameters()))
        index = (7, 9)
        delta = torch.zeros_like(drive)
        delta[index] = 1e-3
        with torch.no_grad():
            finite_difference = ((twin(drive + delta) - twin(drive - delta)) * weights).mean() / 2e-3
        torch.testing.assert_close(drive.grad[index], finite_difference, atol=2e-5, rtol=0.03)


if __name__ == "__main__":
    unittest.main()
