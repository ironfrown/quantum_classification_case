# Quantum Classification Case Study:<br>QNN and VQC in Qiskit 

- **Author:** Jacob Cybulski ([website](https://jacobcybulski.com/))
- **Aims:** *This mini-workshop focuses on quantum classification. A case study of quantum model creation and scoring are presented using a QNN, VQC and kernel methods in Qiskit, and relying on the Banknote Authentication and Swiss Roll datasets.*
- **Datasets:**
  - from ucimlrepo import fetch_ucirepo (_**banknote authentication**_)
  - from sklearn.datasets import _**make_swiss_roll**_
- **Start Date:**
  - v1.0 (Oct 1, 2026): Created with model creation
- **Updates:**
  - v1.2 (Dec 14, 2026): Released QNN, QVC and SVM cases

### Folders
- installation: a guide for Linux installation
- legacy: previous versions of files
- plots: a collection of saved plots
- slides: PDF of workshop slides
- utils: utilities 
  
### Important demonstration notebooks
*Experiment with: circuit changes (the number of layers, entanglement pattern, training parameters, etc.), training epochs, optimisers and their learning parameters, selection of loss function. The more advanced tasks could include changes to: encoding type (e.g. angle encoding), the number of qubits (how?), interpretations of measurement results, changing the decision treshold, etc. Observe the impact of your changes on training and test performance (cost and accuracy).*
- tute_build_simple_qnn_vX_x.ipynb:<br>creates a sample QNN model
- tute_class_qnn_vX_x_bank_run_epNNN_OPT.ipynb:<br>
  trains and tests a QNN on Bank Authentication data, with OPT optimiser over NNN epochs.
- tute_class_vqc_vX_x_bank_run_epNNN_OPT.ipynb:<br>
  trains and tests a VQC on Bank Authentication data, with OPT optimiser over NNN epochs.
- simple_class_svm_vX_x_bank.ipynb:<br>
  investigates effectiveness of ZZ feature map against classical kernels.

### Utilities
- utils/classification_plots.py:<br>
  Plots 2D decision boundaries around 2 selected vars, the rest are at meadian values.
- utils/pca_classification_plots.py:<br>
  Plots 2D decision boundaries around 2 selected principal components.
- utils/performance_plots.py:<br>
  Plots very flexible performance charts

### Installation instructions
- I have included only installation for Linux (see "installation" folder).
- However, if you are on Windows or MacOS and a Python user then<br>
  instructions are very much generic for you.
- If you use Anaconda or Miniconda the instructions are there.
- If you use a "venv" Python virtual environment then you already know.

### Qiskit versions
- qiskit 2.6.2
- qiskit-aer 0.18.4
- qiskit-ibm-runtime 0.52.1
- qiskit-machine-learning 0.9.1
- qiskit-mitigation 0.1.1
- qiskit-qasm3-import 0.6.0
