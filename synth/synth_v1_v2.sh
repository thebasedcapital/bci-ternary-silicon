#!/usr/bin/env bash
set -euo pipefail
cd ~/scratch/bci_v2_signoff

echo "=== YOSYS SKY130HD SYNTHESIS: v1 (bci_ternary_core.v) ==="
yosys -q -l synth_v1_sky130hd.log -p "
read_verilog bci_ternary_core.v;
synth -nofsm -top bci_ternary_core;
stat;
read_liberty -lib pdk/sky130_fd_sc_hd__tt_025C_1v80.lib;
dfflibmap -liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib;
abc -liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib;
clean;
stat -liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib;
"

echo "=== YOSYS SKY130HD SYNTHESIS: v2 (bci_ternary_core_v2.v) ==="
yosys -q -l synth_v2_sky130hd.log -p "
read_verilog bci_ternary_core_v2.v;
synth -nofsm -top bci_ternary_core_v2;
stat;
read_liberty -lib pdk/sky130_fd_sc_hd__tt_025C_1v80.lib;
dfflibmap -liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib;
abc -liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib;
clean;
stat -liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib;
write_verilog -noattr bci_ternary_core_v2_sky130hd_netlist.v;
"

echo "=== SUMMARY ==="
python3 - << 'PY'
import re
for tag, fn in [("v1", "synth_v1_sky130hd.log"), ("v2", "synth_v2_sky130hd.log")]:
    txt = open(fn).read()
    m_mul = re.findall(r"\$(?:mul|div|mod)\b.*", txt)
    areas = re.findall(r"Chip area for module.*", txt)
    seq_areas = re.findall(r"of which used for sequential elements.*", txt)
    cells = re.findall(r"Number of cells:\s+\d+", txt)
    dffs  = re.findall(r"sky130_fd_sc_hd__df\w+\s+\d+", txt)
    tot_dff = sum(int(x.split()[-1]) for x in dffs)
    print(f"--- {tag} ({fn}) ---")
    print("  mul/div/mod matches:", m_mul)
    print("  cells (pre-map, post-map):", cells[-2:] if len(cells)>=2 else cells)
    print("  total sky130 DFF cells:", tot_dff)
    print("  area:", areas[-1] if areas else "NONE")
    print("  seq area:", seq_areas[-1] if seq_areas else "NONE")
PY
