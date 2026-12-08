PyTorch mit CUDA installieren:

https://pytorch.org/get-started/locally/

> nvidia-smi

Driver: 13.4

pip install torch --index-url https://download.pytorch.org/whl/cu134
pip install transformers scipy levenshtein


Original data:

Download sentences.zip from https://zenodo.org/records/21703081
and extract it in this folder


HOWTO:

> python prepare_data.py
> python train.py
> python inference.py

Use device: cpu
Train dataset size: 20389, test dataset size: 5097
Input dim: 773, number of classes: 542
Epoch [1/10] elapsed time: 11.11s - train loss: 2.9053 - test_acc: 61.31%
Epoch [2/10] elapsed time: 22.28s - train loss: 1.0627 - test_acc: 68.57%
Epoch [3/10] elapsed time: 33.86s - train loss: 0.7778 - test_acc: 71.20%
Epoch [4/10] elapsed time: 45.76s - train loss: 0.6193 - test_acc: 71.75%
Epoch [5/10] elapsed time: 57.53s - train loss: 0.5033 - test_acc: 71.81%
Epoch [6/10] elapsed time: 68.93s - train loss: 0.4156 - test_acc: 73.26%
Epoch [7/10] elapsed time: 80.44s - train loss: 0.3536 - test_acc: 74.24%
Epoch [8/10] elapsed time: 92.59s - train loss: 0.2858 - test_acc: 74.28%
Epoch [9/10] elapsed time: 104.19s - train loss: 0.2425 - test_acc: 73.51%
Epoch [10/10] elapsed time: 115.92s - train loss: 0.1978 - test_acc: 74.59%
