OPENQASM 2.0;
include "qelib1.inc";
qreg q[8];
cx q[6],q[2]; // bops-column=30
t q[6]; // bops-column=31
s q[3]; // bops-column=32
cx q[6],q[2]; // bops-column=34
