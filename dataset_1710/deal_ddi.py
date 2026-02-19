import pandas as pd
import numpy as np

# ddi = pd.read_csv('/Users/charly/Downloads/MKG-FENN-main/Code and Datasets/dataset3/new_final_DDI.csv')

# ddi['Maps'] = ddi['Map'] - 1

# result1 = {}
# result2 = {}
# with open('/home/jy/桌面/MKG/dataset3/dataset3.txt', 'r') as f:
#     for line in f:
#         l = line.strip().split('//')
#         drug_0 = l[0]
#         drug_1 = l[1]
#         if drug_0 not in result1:
#             result1[drug_0] = 1
#         if drug_1 not in result2:
#             result2[drug_1] = 1

# print(result2)

result = {}
inx = 0
with open('/home/jy/桌面/MKG/dataset/dataset2.txt', 'r') as f:
    for line in f:
        l = line.strip().split('//')
        if l[0] not in result:
            result[l[0]] = [int(l[1])]
        else:
            result[l[0]].append(int(l[1]))

final = np.zeros((572, 1024))
inx = 0
for key, arr in result.items():
    for i in arr:
        final[inx][i-1] = 1.0
    inx += 1

all = {'final': final.tolist()}

import json
with open('/home/jy/桌面/MKG/dataset/all.json', 'w') as f:
    json.dump(all, f)
print(final)

