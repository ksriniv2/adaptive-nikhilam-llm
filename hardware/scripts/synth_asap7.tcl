# synth_asap7.tcl
# Logic Synthesis and Gate-Level Mapping targeting ASAP7 7.5T RVT NLDM Predictive PDK
# Author: Karthik Srinivasan
#
# Usage:
#   yowasp-yosys -c hardware/scripts/synth_asap7.tcl

if {![info exists TOP]} {
    set TOP "nikhilam_mac_int4"
}
if {![info exists OUT_TAG]} {
    set OUT_TAG $TOP
}

puts "================================================================="
puts " ASAP7 7.5T RVT FinFET Standard Cell Synthesis: $TOP ($OUT_TAG)"
puts "================================================================="

# 1. Read SystemVerilog RTL Source
yosys read_verilog -sv hardware/rtl/${TOP}.sv

# 2. Elaborate Design Hierarchy
yosys hierarchy -top ${TOP}

# 3. Generic Synthesis Passes
yosys proc
yosys opt
yosys memory
yosys opt
yosys fsm
yosys opt
yosys techmap
yosys opt

# 4. Target Standard Cell Mapping (ASAP7 7.5T RVT TT NLDM Liberty files)
yosys dfflibmap -liberty hardware/asap7/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib
yosys abc -D 1000 \
    -liberty hardware/asap7/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib \
    -liberty hardware/asap7/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib \
    -liberty hardware/asap7/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib \
    -liberty hardware/asap7/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib \
    -script "+strash;ifraig;scorr;dc2;dretime;strash;&get -n;&dch -f;&nf {D};&put;stime"

# 5. Clean up and report area/cell count
yosys clean
yosys opt_clean -purge

# 6. Report gate counts and cell breakdown
yosys stat \
    -liberty hardware/asap7/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib \
    -liberty hardware/asap7/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib \
    -liberty hardware/asap7/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib \
    -liberty hardware/asap7/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib \
    -liberty hardware/asap7/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib

# 7. Write synthesized gate-level netlist
yosys write_verilog -noattr hardware/synth/${OUT_TAG}_asap7_netlist.v
puts "Synthesis complete: output written to hardware/synth/${OUT_TAG}_asap7_netlist.v"
