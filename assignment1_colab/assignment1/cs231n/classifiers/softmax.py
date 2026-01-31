from builtins import range
import numpy as np
from random import shuffle
# from past.builtins import xrange


def softmax_loss_naive(W, X, y, reg):
    """
    Softmax loss function, naive implementation (with loops)

    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.

    Inputs:
    - W: A numpy array of shape (D, C) containing weights.
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
    - reg: (float) regularization strength

    Returns a tuple of:
    - loss as single float
    - gradient with respect to weights W; an array of same shape as W
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)

    # compute the loss and the gradient
    num_classes = W.shape[1]
    num_train = X.shape[0]
    for i in range(num_train):
        scores = X[i].dot(W)
        # print(f"scores.shape: {scores.shape}") (10,)
        # compute the probabilities in numerically stable way
        scores -= np.max(scores)
        p = np.exp(scores)
        p /= p.sum()  # normalize
        logp = np.log(p)

        loss -= logp[y[i]]  # negative log probability is the loss

        # WORKING FOR GRADIENT
        # print(f"DLDW.shape : {DLDW.shape}")
        # print(f"dW.shape : {dW.shape}")
        # gradient is (p - 1)dot X.T for correct class and P dot X.T for wrong class
        for j in range(num_classes):
            if y[i] == j:
                DLDW = np.dot(p[j] - 1, X[i].T)
            else:
                DLDW = np.dot(p[j], X[i].T)
            dW[:, j] += DLDW  


    # normalized hinge loss plus regularization
    loss = loss / num_train + reg * np.sum(W * W)

    #############################################################################
    # TODO:                                                                     #
    # Compute the gradient of the loss function and store it dW.                #
    # Rather that first computing the loss and then computing the derivative,   #
    # it may be simpler to compute the derivative at the same time that the     #
    # loss is being computed. As a result you may need to modify some of the    #
    # code above to compute the gradient.                                       #
    #############################################################################

    dW = dW/num_train + 2 * reg * W
    return loss, dW


def softmax_loss_vectorized(W, X, y, reg):
    """
    Softmax loss function, vectorized version.

    Inputs and outputs are the same as softmax_loss_naive.
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)


    #############################################################################
    # TODO:                                                                     #
    # Implement a vectorized version of the softmax loss, storing the           #
    # result in loss.                                                           #
    #############################################################################
    # print(f"W.shape : {W.shape}")
    # print(f"X.shape : {X.shape}")
    scores = np.dot(X, W) #(500, 10) each row has scores for all 10 classes 
    # print(f"scores.shape : {scores.shape}")
    maxScoresInEachDataPoint = np.max(scores, axis= 1 , keepdims = True)
    # print(f"maxScoresInEachDataPoint.shape: {maxScoresInEachDataPoint.shape}")
    # compute the probabilities in numerically stable way
    scores -= maxScoresInEachDataPoint

    p = np.exp(scores)
    # print(f"p.shape : {p.shape}")
    # print(f"p.sum().shape : {p.sum().shape}")
    prob = p/np.sum(p,axis= 1, keepdims=True)
    # print(f"prob.shape : {prob.shape}")


    logp = -np.log(prob[np.arange(X.shape[0]), y])
    # print(f"logp.shape : {logp.shape}")
    loss = np.mean(logp) + reg * np.sum(W*W)


    #############################################################################
    # TODO:                                                                     #
    # Implement a vectorized version of the gradient for the softmax            #
    # loss, storing the result in dW.                                           #
    #                                                                           #
    # Hint: Instead of computing the gradient from scratch, it may be easier    #
    # to reuse some of the intermediate values that you used to compute the     #
    # loss.                                                                     #
    #############################################################################
    # logp (500,) X(500, 10)
    # dw = X.T(prob -1) for the correct class otherwise X.T dot prob
    dscores = prob.copy()
    dscores[np.arange(X.shape[0]), y ] -= 1
    dscores /= X.shape[0]
    # DLDW = np.dot(dscores, X.T)
    dW += X.T.dot(dscores) 
    # print(f"DLDW.shape : {DLDW.shape}") 

    


    return loss, dW
