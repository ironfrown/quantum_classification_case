# Quantum Classification Case Study:<br>QNN and VQC in Qiskit 

- **Author:** Jacob Cybulski ([website](https://jacobcybulski.com/))
- **Aims:** *This mini-workshop focuses on quantum classification. A case study of quantum model creation and scoring will be presented using a QNN and VQC in Qiskit, and relying on the Banknote Authentication dataset.*
- **Datasets:**
  - from ucimlrepo import fetch_ucirepo (_**banknote authentication**_)
  - from sklearn.datasets import _**make_swiss_roll**_
- **Start Date:**
  - v1.0 (Oct 1, 2026): Created with model creation
- **Updates:**
  - v1.2 (Dec 14, 2026): Released QNN, QVC and SVM cases

### Folders
- legacy: previous versions of files
- plots: a collection of saved plots
- slides: PDF of workshop slides
- utils: utilitoes 
  
### Important notebooks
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

### Qiskit version
- qiskit 2.6.2
- qiskit-aer 0.18.4
- qiskit-ibm-runtime 0.52.1
- qiskit-machine-learning 0.9.1
- qiskit-mitigation 0.1.1
- qiskit-qasm3-import 0.6.0
