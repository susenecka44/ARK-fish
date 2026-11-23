"""
Re-use of the generic building blocks of the SMAL parameter-recovery code
(SMAL/smal_online_V1.0/smal_fit). They are imported, not copied, so there is a
single implementation of e.g. the Levenberg-Marquardt solver and the exact
point-to-triangle distance.
"""
import os
import sys

SMAL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "SMAL", "smal_online_V1.0"))
if SMAL_DIR not in sys.path:
    sys.path.insert(0, SMAL_DIR)

from smal_fit.fit_corr import kabsch  # noqa: E402,F401
from smal_fit.fit_nocorr import (  # noqa: E402,F401
    closest_point_on_triangles,
    compatible_nn,
    gm_weights,
    pca_frame,
    sample_surface,
    signed_axis_rotations,
    umeyama,
)
from smal_fit.optim import levenberg_marquardt  # noqa: E402,F401
from smal_fit.smal_io import read_ply, write_ply  # noqa: E402,F401
from smal_fit.smal_torch import rodrigues, vertex_normals  # noqa: E402,F401
