import numpy as np
import math as mt

def scale(object, low, high):
    scale_object = low + (
        0.5
        * (object + 1.0)
        * (high - low)
    )

    return scale_object

def quat_to_eular(w, x, y, z):
    pitch = mt.asin(2*(w*y - x*z))
    roll = mt.atan2(2*(w*x + y*z), 1 - 2*(x**2 + y**2))
    yaw = mt.atan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))

    eular = np.array(
        [roll, pitch, yaw],
        dtype=np.float64,
    )

    return eular