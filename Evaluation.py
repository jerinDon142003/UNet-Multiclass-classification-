import numpy as np
import matplotlib as plt

f1 = open("training_log_final.txt", "r+")

read = str(f1.read()).split("AdamW")

train_loss = []
val_loss = []

for i in read:
    s = i.split()
    train_loss.append(int(s[1][5:]))
    val_loss.append(int(s[3][5:]))

print(train_loss)
print(val_loss)

# 3, 5   15, 17
