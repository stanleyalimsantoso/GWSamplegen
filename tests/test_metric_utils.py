import unittest
from unittest.mock import Mock, patch
import types
import numpy as np
from numpy.testing import assert_allclose
from GWSamplegen.metric_utils import bank_coordinates, build_metric, get_point_distance, metric_coordinates, metric_from_tangents, validate_matrix

class MetricTests(unittest.TestCase):

    def setUp(self):
        self.point = np.array([30.0, 20.0, 0.2, -0.1, 0.1])
        self.df = 0.25
        self.f = np.arange(1025) * self.df
        self.h = np.exp(-((self.f - 100) / 55) ** 2).astype(complex)
        self.psd = 1 + (self.f / 200) ** 2

    def metric(self, derivatives):
        return metric_from_tangents(self.h, derivatives, self.psd, self.df, 20, 256)[0]

    def test_component_order_and_bank_layout(self):
        reversed_point = self.point[[1, 0, 3, 2, 4]]
        assert_allclose(metric_coordinates(reversed_point), metric_coordinates(self.point))
        bank = np.array([[0, 30, 20, 0.2, -0.1, 20, 0.1], [0, 20, 30, -0.1, 0.2, 10, 0.3]])
        expected = np.array([self.point, [30, 20, 0.2, -0.1, 0.3]])
        assert_allclose(bank_coordinates(bank), metric_coordinates(expected))
        with self.assertRaises(ValueError):
            bank_coordinates(bank[:, :6])

    def test_coordinate_conversion_has_no_bank_domain_cuts(self):
        metric_coordinates([3, 2, -1.2, 1.2, 0.8])
        for value in (0, np.nan):
            point = self.point.copy()
            point[0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                metric_coordinates(point)

    def test_eccentricity_affects_distances_and_supports_template_metrics(self):
        points = np.array([self.point, self.point, self.point])
        points[:, 4] += [0, 0.01, 0.02]
        coordinates = metric_coordinates(points)
        metric = np.diag([1, 2, 3, 4, 100])
        assert_allclose(get_point_distance(coordinates, self.point, metric), [0, 0.01, 0.04])
        matrices = np.array([metric, 2 * metric, 3 * metric])
        assert_allclose(get_point_distance(coordinates, self.point, matrices), [0, 0.02, 0.12])
        self.assertEqual(get_point_distance(np.empty((0, 5)), self.point, metric).size, 0)
        assert_allclose(get_point_distance(coordinates, self.point, -metric), 0)

    def test_amplitude_phase_time_are_projected_out(self):
        derivatives = np.array([self.h, 1j * self.h, -2j * np.pi * self.f * self.h, np.zeros_like(self.h), np.zeros_like(self.h)])
        self.assertLess(np.max(np.abs(self.metric(derivatives))), 1e-23)

    def test_phase_curvature_normalization_and_half_factor(self):
        phase = (self.f / 100) ** 2
        derivatives = np.zeros((5, len(self.h)), complex)
        derivatives[0] = 1j * phase * self.h
        selected = (self.f >= 20) & (self.f < 256)
        weights = np.abs(self.h[selected]) ** 2 / self.psd[selected]
        weights /= weights.sum()
        design = np.column_stack([np.ones(selected.sum()), self.f[selected]])
        coefficients = np.linalg.lstsq(design * np.sqrt(weights[:, None]), phase[selected] * np.sqrt(weights), rcond=None)[0]
        expected = 0.5 * np.sum(weights * (phase[selected] - design @ coefficients) ** 2)
        assert_allclose(self.metric(derivatives)[0, 0], expected, rtol=1e-13)
        (scaled, _) = metric_from_tangents(7 * self.h, 7 * derivatives, self.psd, self.df, 20, 256)
        assert_allclose(scaled, self.metric(derivatives), rtol=1e-13, atol=1e-16)

    def test_monochromatic_waveform_drops_degenerate_time_direction(self):
        h = np.zeros_like(self.h)
        h[400] = 1
        (metric, info) = metric_from_tangents(h, np.tile(h, (5, 1)), self.psd, self.df, 20, 256)
        self.assertEqual(info['nuisance_rank'], 1)
        assert_allclose(metric, 0)

    def test_builder_rejects_unsupported_model(self):
        with self.assertRaises(NotImplementedError):
            build_metric(self.point, self.psd, approximant='DALI', delta_f=self.df)

    def test_sensitivity_bridge_projects_supplied_tangents_without_reference_fallback(self):
        derivatives = np.zeros((5, len(self.h)), complex)
        derivatives[4] = 1j * (self.f / 100) ** 2 * self.h
        diagnostics = {}
        backend = types.ModuleType('GWSamplegen._metric.forward_sensitivity')
        backend.frequency_domain_tangents = Mock(return_value=(self.h, derivatives, diagnostics))
        package = types.ModuleType('GWSamplegen._metric')
        package.__path__ = []
        with patch.dict('sys.modules', {'GWSamplegen._metric': package, 'GWSamplegen._metric.forward_sensitivity': backend}):
            with patch('GWSamplegen.metric_utils.validate_matrix', wraps=validate_matrix) as validate:
                (metric, info) = build_metric(self.point, self.psd, delta_f=self.df, f_upper=256)
            validate.assert_called_once()
            assert_allclose(metric, self.metric(derivatives))
            self.assertEqual(info['derivative_method'], 'sensitivity')
            self.assertEqual(backend.frequency_domain_tangents.call_count, 1)
            (args, kwargs) = backend.frequency_domain_tangents.call_args
            assert_allclose(args[0], metric_coordinates(self.point))
            self.assertEqual(kwargs['rel_anomaly'], 0)
            self.assertEqual(kwargs['conditioning'], 1)
            self.assertEqual(kwargs['f_ref'], 20)
            self.assertEqual(kwargs['physical_masses'], tuple(self.point[:2]))
            self.assertEqual(kwargs['rtol'], 1e-11)
            self.assertEqual(kwargs['atol'], 1e-13)

    def test_original_masses_survive_coordinate_round_trip(self):
        point = np.array([19.87654321098765, 37.12345678901235, -0.2, 0.3, 0.1])
        backend = types.ModuleType('GWSamplegen._metric.forward_sensitivity')
        backend.frequency_domain_tangents = Mock(return_value=(self.h, np.zeros((5, len(self.h))), {}))
        with patch.dict('sys.modules', {'GWSamplegen._metric.forward_sensitivity': backend}):
            build_metric(point, self.psd, delta_f=self.df, f_upper=256)
        backend.frequency_domain_tangents.assert_called_once()
        self.assertEqual(backend.frequency_domain_tangents.call_args.kwargs['physical_masses'], (point[1], point[0]))

    def test_analysis_lower_changes_projection_without_changing_eccentricity_reference(self):
        derivatives = np.zeros((5, len(self.h)), complex)
        derivatives[4] = 1j * (self.f / 100) ** 2 * self.h
        backend = types.ModuleType('GWSamplegen._metric.forward_sensitivity')
        backend.frequency_domain_tangents = Mock(return_value=(self.h, derivatives, dict(parameters=['ln_M', 'ln_q', 'spin1z', 'spin2z', 'eccentricity'], derivative_method='sensitivity', complete=True)))
        with patch.dict('sys.modules', {'GWSamplegen._metric.forward_sensitivity': backend}):
            (metric, info) = build_metric(self.point, self.psd, delta_f=self.df, f_upper=256.0, analysis_lower=40.0)
        self.assertEqual(info['kmin'], 160)
        self.assertEqual(backend.frequency_domain_tangents.call_args.kwargs['f_lower'], 20.0)
        self.assertEqual(backend.frequency_domain_tangents.call_args.kwargs['f_ref'], 20.0)
        (expected, _) = metric_from_tangents(self.h, derivatives, self.psd, self.df, 40.0, 256.0)
        assert_allclose(metric, expected)

    def test_sensitivity_failure_propagates_without_calling_reference(self):
        backend = types.ModuleType('GWSamplegen._metric.forward_sensitivity')
        backend.frequency_domain_tangents = Mock(side_effect=RuntimeError('missing QC trajectories'))
        package = types.ModuleType('GWSamplegen._metric')
        package.__path__ = []
        with patch.dict('sys.modules', {'GWSamplegen._metric': package, 'GWSamplegen._metric.forward_sensitivity': backend}):
            with self.assertRaisesRegex(RuntimeError, 'missing QC trajectories'):
                build_metric(self.point, self.psd, delta_f=self.df, f_upper=256)
if __name__ == '__main__':
    unittest.main()
