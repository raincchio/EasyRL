import numpy as np

def KL(pa, pb):
    return (pa * np.log(pa / pb)).sum()

p1 = np.array([0.1, 0.2, 0.7])
p2 = np.array([0.3,0.4,0.3])

q1 = np.array([0.2, 0.2,0.6])
q2= np.array([0.8, 0.1,0.1])
_lamda = 0.3

for i in range(1,10):
    _lamda = i*0.1
    print(p1*_lamda+(1-_lamda)*p2)
    print('KL:',KL(_lamda *p1+(1-_lamda)*p2, _lamda *q1+(1-_lamda)*q2), 'Expect KL:', _lamda*KL(p1,q1)+(1-_lamda)*KL(p2,q2))

# for i in range(20):
#     data = np.random.random((1*3))
#     pd = data/data.sum()
#     kl1 = KL(pd, p2)
#     kl2 = KL(p2, pd)
#     print('sum of two KL', kl1+kl2, 'KL1',kl1, 'KL2', kl2)
