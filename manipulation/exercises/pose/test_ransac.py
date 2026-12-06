import unittest
from copy import deepcopy

import numpy as np
import timeout_decorator
from gradescope_utils.autograder_utils.decorators import weight
from pydrake.all import RollPitchYaw, RotationMatrix


class TestRANSAC(unittest.TestCase):
    def __init__(self, test_name, notebook_locals):
        super().__init__(test_name)
        self.notebook_locals = notebook_locals
        self.ransac_student = self.notebook_locals["ransac"]
        self.fit_plane = self.notebook_locals["fit_plane"]

    @weight(4)
    @timeout_decorator.timeout(2.0)
    def test_ransac(self):
        """Test ransac method"""
        simple_cloud = np.array(
            [
                [0, 1, 0],
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0.2, 0.5, 0],
                [2, 4, 1],
            ]
        ).T
        # Move the plane off the coordinate axes and away from the origin, so
        # that mistakes such as passing transposed samples to model_fit_func
        # cannot recover the correct plane by coincidence.
        R = RotationMatrix(RollPitchYaw(0.3, -0.5, 0.7)).matrix()
        p = np.array([0.1, -0.2, 0.3])
        simple_cloud = R @ simple_cloud + p[:, None]
        plane_expected = np.append(R[:, 2], -R[:, 2].dot(p))

        rng = np.random.default_rng(135)
        inlier_count, plane_student = self.ransac_student(
            simple_cloud, self.fit_plane, rng, 1e-5, 100
        )
        self.assertEqual(
            inlier_count, 5, "ransac implementation returned the wrong inlier count"
        )
        self.assertIsNotNone(plane_student, "ransac implementation returned no plane")
        plane_student = np.asarray(plane_student, dtype=float)
        # The plane is only defined up to sign.
        self.assertTrue(
            np.allclose(plane_student, plane_expected, atol=1e-6)
            or np.allclose(plane_student, -plane_expected, atol=1e-6),
            "ransac implementation incorrect",
        )

    @weight(2)
    @timeout_decorator.timeout(8.0)
    def test_outlier_removal(self):
        """Test outlier removal"""
        # check whether outlier is in student's answer
        remove_plane = self.notebook_locals["remove_plane"]
        bunny_w_plane = self.notebook_locals["bunny_w_plane"]
        bunny_w_plane_copy = deepcopy(bunny_w_plane)

        rng = np.random.default_rng(135)
        student_answer = remove_plane(bunny_w_plane, self.ransac_student, rng, tol=1e-4)

        outliers = []
        plane_equation = np.array([0.0, 0.0, 1.0, 0.0])
        dst = plane_equation[:3].dot(bunny_w_plane_copy) + plane_equation[3]
        for i in range(len(dst)):
            if abs(dst[i]) < 1e-6:
                outliers.append(bunny_w_plane_copy[:, i])
        outliers = np.asarray(outliers)
        for pnt in student_answer.T:
            self.assertTrue(
                not (pnt in outliers),
                "found unremoved points on the planar surface",
            )
