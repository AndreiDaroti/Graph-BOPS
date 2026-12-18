OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
t q[0]; // bops-column=0
h q[2]; // bops-column=0
s q[2]; // bops-column=1
h q[0]; // bops-column=3
h q[2]; // bops-column=3
s q[1]; // bops-column=4
s q[2]; // bops-column=4
s q[0]; // bops-column=5
h q[2]; // bops-column=5
h q[0]; // bops-column=6
s q[2]; // bops-column=6
t q[0]; // bops-column=7
h q[2]; // bops-column=8
h q[0]; // bops-column=9
sdg q[1]; // bops-column=9
s q[2]; // bops-column=9
s q[0]; // bops-column=10
h q[2]; // bops-column=10
h q[0]; // bops-column=12
s q[2]; // bops-column=12
t q[0]; // bops-column=13
h q[2]; // bops-column=13
h q[0]; // bops-column=14
t q[2]; // bops-column=14
t q[0]; // bops-column=15
h q[2]; // bops-column=15
