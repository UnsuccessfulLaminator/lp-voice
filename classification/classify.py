from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("data1")
parser.add_argument("data2")

args = parser.parse_args()

import numpy as np



data1 = np.loadtxt(args.data1)
data2 = np.loadtxt(args.data2)

if data1.shape[1] != data2.shape[1]:
    print("Datasets must have the same number of columns")
    exit(1)

mat = np.empty((data1.shape[0]+data2.shape[0], data1.shape[1]+1))
mat[:data1.shape[0], :-1] = data1
mat[data1.shape[0]:, :-1] = data2
mat[:, -1] = -1

vec = (np.arange(mat.shape[0]) >= data1.shape[0])*2-1
sol = np.linalg.lstsq(mat, vec)[0]

print("Coefficients:")

for coeff in sol[:-1]:
    print(" ", coeff)

n_correct = (np.sign(mat @ sol) == vec).sum()

print("Threshold:\n ", sol[-1])
print("\nClassifies {}/{} correctly".format(n_correct, mat.shape[0]))
