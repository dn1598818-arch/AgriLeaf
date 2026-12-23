import os

from modules.m01_quality import run_m01
from modules.m02_point_piecewise import run_m02
from modules.m03_histogram import run_m03
from modules.m04_spatial_filter import run_m04
from modules.m05_frequency import run_m05

RAW_IMG = "data/raw/leaf_01.jpg"
GOLDEN_REF = "data/golden_ref.png"
TEMPLATE = "data/template.png"

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    run_m01(RAW_IMG)
    run_m02(gamma=None, A=40, B=115)
    run_m03(ref_path=GOLDEN_REF)
    run_m04(tpl_path=TEMPLATE)
    run_m05(D0=60, n=2)

    print("Xong module 1-5, xem ket qua trong thu muc outputs/")
