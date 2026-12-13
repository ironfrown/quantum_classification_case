# Support functions for quantum classification
# Author: Jacob Cybulski, jacob[at]enquanted.com
# Aims: Provide support for QNN classifier
# Date: 2024-2026

### Initial settings

import sys
sys.path.append('.')
sys.path.append('..')
sys.path

import matplotlib.pyplot as plt
import numpy as np
import pylab
import math
from IPython.display import clear_output

from matplotlib import set_loglevel
set_loglevel("error")

### Libraries used in QNN development

from qiskit import ClassicalRegister, QuantumRegister
from qiskit import QuantumCircuit
from qiskit.circuit.library import RealAmplitudes, TwoLocal, ZFeatureMap, ZZFeatureMap
from qiskit.circuit import Parameter


### Creates a circuit encoding a sequence 
#   - Adds H gates to position each qubit at a "zero" position
#   - Each sequence value y-rotates the qubit state either up (negative) or down (positive)
#   - Use only as many input values as the number of qubits, if not enough provided zero rotations are added
#
#   qubits_no: Number of qubits
#   input_no: Number of values in a sequence
#   optional classreg=False: Flag indicating if a classical register is to be added
#   optional meas_q=None: Indicates the qubit to be measured, active only when classreg=True
#   returns: Circuit encoding a sequence
#   returns: Circuit parameters
def sequence_encoder(qubit_no, input_no=None, classreg=False, meas_q=None, label='S'):

    if input_no == None: 
        input_no = qubit_no
    used_sgates = 0

    qr = QuantumRegister(qubit_no, 'q')
    cr = ClassicalRegister(1, 'meas')
    if classreg:
        seq = QuantumCircuit(qr, cr, name='sequence')
    else:
        seq = QuantumCircuit(qr, name='sequence')

    # Data-encoding circuit block, packs different input vars
    for q in range(qubit_no):
        seq.h(q)
        if q > input_no:
            seq.ry(0, q)
        else:
            param_x = Parameter(label+'('+str(used_sgates)+')') if used_sgates < input_no else 0
            seq.ry(param_x, q)
        used_sgates += 1

    if classreg and meas_q != None:
        seq.measure(meas_q, 0)

    return seq, seq.parameters[:]


### Encodes the sequence using ZZFeatureMap
def sequence_zz_encoder(qubit_no, input_no=None, reps=1, classreg=False, meas_q=None, label='S', insert_barriers=True):

    if input_no == None: 
        input_no = qubit_no
    used_sgates = 0

    qr = QuantumRegister(qubit_no, 'q')
    cr = ClassicalRegister(1, 'meas')
    if classreg:
        seq = QuantumCircuit(qr, cr, name='sequence')
    else:
        seq = QuantumCircuit(qr, name='sequence')

    # Data-encoding circuit block
    fm = ZZFeatureMap(input_no, reps=reps, parameter_prefix=label, insert_barriers=insert_barriers)
    seq.append(fm, qargs=range(fm.num_qubits))
    seq.barrier()

    if classreg and meas_q != None:
        seq.measure(meas_q, 0)

    return seq, seq.parameters[:]


### Creates an ansatz to be used for QAE Encoder/Decoder
#   num_latent: size of the latent area
#   num_trash: size of the trash area
#   reps: number of repeating layers
#   ent: type of entanglement layer (linear, reverse_linear, full, circular, sca, pairwise)

# Standard ansatz based Ry and Cx
def ansatz(num_qubits, reps=3, ent='sca', insert_barriers=False, label='A'):
    anz = RealAmplitudes(num_qubits, reps=reps, entanglement=ent, insert_barriers=insert_barriers,
                        parameter_prefix=label)
    return anz

# Standard ansatz based Ry and Cx
def ansatz_xy(num_qubits, reps=3, ent='sca', insert_barriers=False, label='A', 
              rotation_blocks=['rx', 'ry'], entanglement_blocks='cx'):
    anz = TwoLocal(num_qubits, rotation_blocks=rotation_blocks, entanglement_blocks=entanglement_blocks, 
                   reps=reps, entanglement=ent, insert_barriers=insert_barriers, parameter_prefix=label)
    return anz
