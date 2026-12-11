#!/bin/sh
# MNIST (pickled, 50k/10k/10k) for the sequential-MNIST task; the file used for the PRX has the SHA-256 below.
cd "$(dirname "$0")" && curl -L -o mnist.pkl.gz https://github.com/mnielsen/neural-networks-and-deep-learning/raw/master/data/mnist.pkl.gz
echo "2821e3f12d1b2dfcb7df2bce4935e879407b2fa31e5770acc52c73041cebfb68  mnist.pkl.gz" | shasum -a 256 -c - || { echo "MNIST file differs from the one used in the PRX"; exit 1; }
