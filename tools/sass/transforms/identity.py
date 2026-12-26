#!/usr/bin/env python3
"""Identity transform: OUT = IN. Reassembles to a byte-identical cubin.
Usage: identity.py IN.cuasm OUT.cuasm [KERNEL_SUBSTR]"""
import shutil
import sys

shutil.copyfile(sys.argv[1], sys.argv[2])
