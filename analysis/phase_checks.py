"""Legacy symmetric-slope sensitivity diagnostic on the saved display-window samples."""

import argparse
import csv
from pathlib import Path

import numpy as np
from hd_cells import phase_slope, SLOPE_LIMIT


def check(archive, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w",newline="") as handle:
        writer=csv.writer(handle,lineterminator="\n")
        writer.writerow(["group","occupied_bins","limit_rad_per_rad","slope","boundary","clcc","resultant","zero_slope_resultant"])
        for p in sorted(archive.glob("*.npz")):
            with np.load(p) as t:
                if "spike_hd" not in t:
                    continue
                x,y=t["spike_hd"],t["phase"]
                for limit in (np.pi,2*np.pi,SLOPE_LIMIT):
                    s,r=phase_slope(x,y,limit)
                    def strength(slope):
                        return abs(np.exp(1j*(y-slope*x)).mean()) if len(y) else np.nan
                    writer.writerow([p.stem,len(x),limit,s,np.isclose(abs(s),limit),r,strength(s),strength(0)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    check(a.archive,a.out)
