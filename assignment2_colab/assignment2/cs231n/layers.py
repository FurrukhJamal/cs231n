from builtins import range
import numpy as np


def affine_forward(x, w, b):
    """Computes the forward pass for an affine (fully connected) layer.

    The input x has shape (N, d_1, ..., d_k) and contains a minibatch of N
    examples, where each example x[i] has shape (d_1, ..., d_k). We will
    reshape each input into a vector of dimension D = d_1 * ... * d_k, and
    then transform it to an output vector of dimension M.

    Inputs:
    - x: A numpy array containing input data, of shape (N, d_1, ..., d_k)
    - w: A numpy array of weights, of shape (D, M)
    - b: A numpy array of biases, of shape (M,)

    Returns a tuple of:
    - out: output, of shape (N, M)
    - cache: (x, w, b)
    """
    out = None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    # 
    xtransformed = np.reshape(x, (x.shape[0], -1))
    
    out = xtransformed.dot(w) + b
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b)
    return out, cache


def affine_backward(dout, cache):
    """Computes the backward pass for an affine (fully connected) layer.

    Inputs:
    - dout: Upstream derivative, of shape (N, M)
    - cache: Tuple of:
      - x: Input data, of shape (N, d_1, ... d_k)
      - w: Weights, of shape (D, M)
      - b: Biases, of shape (M,)

    Returns a tuple of:
    - dx: Gradient with respect to x, of shape (N, d1, ..., d_k)
    - dw: Gradient with respect to w, of shape (D, M)
    - db: Gradient with respect to b, of shape (M,)
    """
    x, w, b = cache
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    # 
    xtransformed = np.reshape(x , (x.shape[0], -1))
    
    dx = dout.dot(w.T) #(10, 5) (6,5)
    dx = np.reshape(dx, x.shape)
    dw = dout.T.dot(xtransformed).T #(10, 5) (10, 2, 3)
    
    db = np.sum(dout, axis = 0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def relu_forward(x):
    """Computes the forward pass for a layer of rectified linear units (ReLUs).

    Input:
    - x: Inputs, of any shape

    Returns a tuple of:
    - out: Output, of the same shape as x
    - cache: x
    """
    out = None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    out = np.maximum(np.zeros(x.shape), x)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = x
    return out, cache


def relu_backward(dout, cache):
    """Computes the backward pass for a layer of rectified linear units (ReLUs).

    Input:
    - dout: Upstream derivatives, of any shape
    - cache: Input x, of same shape as dout

    Returns:
    - dx: Gradient with respect to x
    """
    dx, x = None, cache
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    # 
    dydz = (x > 0)
    dx = dout * dydz
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def softmax_loss(x, y):
    """Computes the loss and gradient for softmax classification.

    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth
      class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < C

    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    loss, dx = None, None

    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    scores = x.copy()
    maxScoresInEachDataPoint = np.max(scores, axis= 1 , keepdims = True)
    scores -= maxScoresInEachDataPoint
    p = np.exp(scores)
    prob = p/np.sum(p,axis= 1, keepdims=True)
    # print(f"prob.shape : {prob.shape}")


    logp = -np.log(prob[np.arange(x.shape[0]), y])
    # print(f"logp.shape : {logp.shape}")
    loss = np.mean(logp)

    dscores = prob.copy()
    dscores[np.arange(x.shape[0]), y ] -= 1
    dscores /= x.shape[0]
    dx = dscores
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return loss, dx


def batchnorm_forward(x, gamma, beta, bn_param):
    """Forward pass for batch normalization.

    During training the sample mean and (uncorrected) sample variance are
    computed from minibatch statistics and used to normalize the incoming data.
    During training we also keep an exponentially decaying running mean of the
    mean and variance of each feature, and these averages are used to normalize
    data at test-time.

    At each timestep we update the running averages for mean and variance using
    an exponential decay based on the momentum parameter:

    running_mean = momentum * running_mean + (1 - momentum) * sample_mean
    running_var = momentum * running_var + (1 - momentum) * sample_var

    Note that the batch normalization paper suggests a different test-time
    behavior: they compute sample mean and variance for each feature using a
    large number of training images rather than using a running average. For
    this implementation we have chosen to use running averages instead since
    they do not require an additional estimation step; the torch7
    implementation of batch normalization also uses running averages.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    mode = bn_param["mode"]
    eps = bn_param.get("eps", 1e-5)
    momentum = bn_param.get("momentum", 0.9)

    N, D = x.shape
    running_mean = bn_param.get("running_mean", np.zeros(D, dtype=x.dtype))
    running_var = bn_param.get("running_var", np.zeros(D, dtype=x.dtype))

    out, cache = None, None
    if mode == "train":
        #######################################################################
        # TODO: Implement the training-time forward pass for batch norm.      #
        # Use minibatch statistics to compute the mean and variance, use      #
        # these statistics to normalize the incoming data, and scale and      #
        # shift the normalized data using gamma and beta.                     #
        #                                                                     #
        # You should store the output in the variable out. Any intermediates  #
        # that you need for the backward pass should be stored in the cache   #
        # variable.                                                           #
        #                                                                     #
        # You should also use your computed sample mean and variance together #
        # with the momentum variable to update the running mean and running   #
        # variance, storing your result in the running_mean and running_var   #
        # variables.                                                          #
        #                                                                     #
        # Note that though you should be keeping track of the running         #
        # variance, you should normalize the data based on the standard       #
        # deviation (square root of variance) instead!                        #
        # Referencing the original paper (https://arxiv.org/abs/1502.03167)   #
        # might prove to be helpful.                                          #
        #######################################################################
        mean = np.mean(x, axis = 0)
        variance = np.var(x, axis = 0)

        # applying the normalization formula
        normalizedX = (x - mean) / (np.sqrt(variance + eps))
        
        # scaling and shifting according to formula in the lecture 6 slide out=γx^+β
        out = gamma * normalizedX   + beta
        
        # updating running mean and variance
        running_mean = momentum * running_mean + (1 - momentum) * mean
        running_var = momentum * running_var + (1 - momentum) * variance 

        cache = (x, mean, variance, normalizedX, gamma, beta ,eps)
        #######################################################################
        #                           END OF YOUR CODE                          #

        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test-time forward pass for batch normalization. #
        # Use the running mean and variance to normalize the incoming data,   #
        # then scale and shift the normalized data using gamma and beta.      #
        # Store the result in the out variable.                               #
        #######################################################################
        # applying normalization
        normalizedX = (x - bn_param["running_mean"]) / (np.sqrt(bn_param["running_var"] + eps) )

        # scalling 
        out = gamma * normalizedX + beta 

        cache = None
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    else:
        raise ValueError('Invalid forward batchnorm mode "%s"' % mode)

    # Store the updated running means back into bn_param
    bn_param["running_mean"] = running_mean
    bn_param["running_var"] = running_var

    return out, cache


def batchnorm_backward(dout, cache):
    """Backward pass for batch normalization.

    For this implementation, you should write out a computation graph for
    batch normalization on paper and propagate gradients backward through
    intermediate nodes.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from batchnorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    # Referencing the original paper (https://arxiv.org/abs/1502.03167)       #
    # might prove to be helpful.                                              #
    ###########################################################################
    # 
    x, mean, variance, normalizedX, gamma, beta ,eps = cache
    dgamma = np.sum(dout * normalizedX , axis = 0)
    dbeta = np.sum(dout * 1, axis = 0)

    N = dout.shape[0]
    dx_hat = dout * gamma
    
    dx = (1. / N) * (variance + eps)**-0.5 * (N * dx_hat - np.sum(dx_hat, axis=0) - normalizedX * np.sum(dx_hat * normalizedX, axis=0))


    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def batchnorm_backward_alt(dout, cache):
    """Alternative backward pass for batch normalization.

    For this implementation you should work out the derivatives for the batch
    normalizaton backward pass on paper and simplify as much as possible. You
    should be able to derive a simple expression for the backward pass.
    See the jupyter notebook for more hints.

    Note: This implementation should expect to receive the same cache variable
    as batchnorm_backward, but might not use all of the values in the cache.

    Inputs / outputs: Same as batchnorm_backward
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    #                                                                         #
    # After computing the gradient with respect to the centered inputs, you   #
    # should be able to compute gradients with respect to the inputs in a     #
    # single statement; our implementation fits on a single 80-character line.#
    ###########################################################################
    # 
    N = dout.shape[0]
    x, mean, variance, normalizedX, gamma, beta ,eps = cache
    dgamma = np.sum(dout * normalizedX , axis = 0)
    dbeta = np.sum(dout * 1, axis = 0)
    
    dstd = 1/(2 * (variance + eps)**0.5)

    dvariance = (2/N) * (x - mean)
    dmean = 1/N

    dy = - 1/np.sqrt(variance)
    upperBranch = dy * dstd * dvariance
    lowerBranch = dy * dmean
    dx = dout * (upperBranch + lowerBranch)
    
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def layernorm_forward(x, gamma, beta, ln_param):
    """Forward pass for layer normalization.

    During both training and test-time, the incoming data is normalized per data-point,
    before being scaled by gamma and beta parameters identical to that of batch normalization.

    Note that in contrast to batch normalization, the behavior during train and test-time for
    layer normalization are identical, and we do not need to keep track of running averages
    of any sort.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - ln_param: Dictionary with the following keys:
        - eps: Constant for numeric stability

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    out, cache = None, None
    eps = ln_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the training-time forward pass for layer norm.          #
    # Normalize the incoming data, and scale and  shift the normalized data   #
    #  using gamma and beta.                                                  #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of  batch normalization, and inserting a line or two of  #
    # well-placed code. In particular, can you think of any matrix            #
    # transformations you could perform, that would enable you to copy over   #
    # the batch norm code and leave it almost unchanged?                      #
    ###########################################################################
    # 
    mean = np.mean(x, axis = 1, keepdims=True)
    # print(f"mean.shape : {mean.shape}")
    variance = np.var(x, axis = 1,  keepdims=True)

    # applying the normalization formula
    normalizedX = (x - mean) / (np.sqrt(variance + eps))
    
    # scaling and shifting according to formula in the lecture 6 slide out=γx^+β
    # out = gamma * normalizedX   + beta
    # reshape gamma/beta for safe broadcasting
    out = normalizedX * gamma.reshape(1, -1) + beta.reshape(1, -1)
    

    cache = (x, mean, variance, normalizedX, gamma, beta ,eps)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def layernorm_backward(dout, cache):
    """Backward pass for layer normalization.

    For this implementation, you can heavily rely on the work you've done already
    for batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from layernorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for layer norm.                       #
    #                                                                         #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of batch normalization. The hints to the forward pass    #
    # still apply!                                                            #
    ###########################################################################
    # 
    # xhat, gamma, mean, var, eps = cache
    x, mean, variance, normalizedX, gamma, beta ,eps = cache
    N, D = dout.shape

    # Step 1: gradients for gamma and beta
    dgamma = np.sum(dout * normalizedX, axis=0)
    dbeta  = np.sum(dout, axis=0)

    # Step 2: backprop through scale
    dxNormX = dout * gamma

    # Step 3: compute dx using LN derivation
    std_inv = 1.0 / np.sqrt(variance + eps)

    # per-feature sums
    # dx = (1.0 / D) * std_inv * (
    #         D * dxNormX
    #         - np.sum(dxNormX, axis=1, keepdims=True)
    #         - normalizedX * np.sum(dxNormX * normalizedX, axis=1, keepdims=True)
    #     )

    dx = (1 /(np.sqrt(variance + eps))) * (dxNormX - 1/D * np.sum(dxNormX, axis = 1, keepdims = True) - normalizedX * (1 / D) * np.sum(dxNormX * normalizedX, axis = 1, keepdims = True) ) 
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta


def dropout_forward(x, dropout_param):
    """Forward pass for inverted dropout.

    Note that this is different from the vanilla version of dropout.
    Here, p is the probability of keeping a neuron output, as opposed to
    the probability of dropping a neuron output.
    See http://cs231n.github.io/neural-networks-2/#reg for more details.

    Inputs:
    - x: Input data, of any shape
    - dropout_param: A dictionary with the following keys:
      - p: Dropout parameter. We keep each neuron output with probability p.
      - mode: 'test' or 'train'. If the mode is train, then perform dropout;
        if the mode is test, then just return the input.
      - seed: Seed for the random number generator. Passing seed makes this
        function deterministic, which is needed for gradient checking but not
        in real networks.

    Outputs:
    - out: Array of the same shape as x.
    - cache: tuple (dropout_param, mask). In training mode, mask is the dropout
      mask that was used to multiply the input; in test mode, mask is None.
    """
    p, mode = dropout_param["p"], dropout_param["mode"]
    if "seed" in dropout_param:
        np.random.seed(dropout_param["seed"])

    mask = None
    out = None

    if mode == "train":
        #######################################################################
        # TODO: Implement training phase forward pass for inverted dropout.   #
        # Store the dropout mask in the mask variable.                        #
        #######################################################################
        mask = np.random.rand(*x.shape) < p 
        out = (x * mask)/ p

        #######################################################################
        #                           END OF YOUR CODE                          #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test phase forward pass for inverted dropout.   #
        #######################################################################
        out = x
        #######################################################################
        #                            END OF YOUR CODE                         #
        #######################################################################

    cache = (dropout_param, mask)
    out = out.astype(x.dtype, copy=False)

    return out, cache


def dropout_backward(dout, cache):
    """Backward pass for inverted dropout.

    Inputs:
    - dout: Upstream derivatives, of any shape
    - cache: (dropout_param, mask) from dropout_forward.
    """
    dropout_param, mask = cache
    mode = dropout_param["mode"]

    dx = None
    if mode == "train":
        #######################################################################
        # TODO: Implement training phase backward pass for inverted dropout   #
        #######################################################################
        dx = dout * mask/dropout_param["p"]
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    elif mode == "test":
        dx = dout
    return dx


def conv_forward_naive(x, w, b, conv_param):
    """A naive implementation of the forward pass for a convolutional layer.

    The input consists of N data points, each with C channels, height H and
    width W. We convolve each input with F different filters, where each filter
    spans all C channels and has height HH and width WW.

    Input:
    - x: Input data of shape (N, C, H, W)
    - w: Filter weights of shape (F, C, HH, WW)
    - b: Biases, of shape (F,)
    - conv_param: A dictionary with the following keys:
      - 'stride': The number of pixels between adjacent receptive fields in the
        horizontal and vertical directions.
      - 'pad': The number of pixels that will be used to zero-pad the input.

    During padding, 'pad' zeros should be placed symmetrically (i.e equally on both sides)
    along the height and width axes of the input. Be careful not to modfiy the original
    input x directly.

    Returns a tuple of:
    - out: Output data, of shape (N, F, H', W') where H' and W' are given by
      H' = 1 + (H + 2 * pad - HH) / stride
      W' = 1 + (W + 2 * pad - WW) / stride
    - cache: (x, w, b, conv_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the convolutional forward pass.                         #
    # Hint: you can use the function np.pad for padding.                      #
    ###########################################################################
    N, C, H , W = x.shape
    # print(f"H : {H}, W : {W} C : {C}")
    F, C, HH, WW = w.shape
    # print(f"F : {F} HH : {HH} WW : {WW} C : {C}")
    # paddedX = np.pad(x[0][0], pad_width=conv_param["pad"], constant_values= 0)
    # print(f"paddedX.shape : {paddedX.shape}")    
    # channels = []
    # for channel in range(C):
    #   paddedX = np.pad(x[0][channel], pad_width=conv_param["pad"], constant_values= 0)
    #   result = []
    #   for height in range(0, H, conv_param["stride"]):
    #     rows = []
    #     for width in range(0,W, conv_param["stride"]):
    #         print(f"paddedX[0:0 + hh][w:w + WW] : \n {paddedX[height: height + HH][width:width + WW]}")
    #         print(f"w[0][0] : {w[0,0]}")
    #         s = np.sum(paddedX[height: height + HH, width:width + WW] * w[0][0])
    #         rows.append(s)
            
            
    #     rows = np.array([rows])
    #     print(f"row.shape : {rows.shape}")
    #     result.append(rows)
    #   Onechannel = np.vstack(result)
    #   print(f"oneCHannel.shape : {Onechannel.shape}")
    #   channels.append(Onechannel)
    # channels = np.vstack([channels])
    # print(f"channels.shape : {channels.shape}")

    # print(f"x.shape : {x.shape}")
    paddedX = np.pad(x, pad_width=((0,0), (0,0), (conv_param["pad"], conv_param["pad"]), (conv_param["pad"], conv_param["pad"])), constant_values= 0)
    # print(f"paddedX.shape : {paddedX.shape}")
    nresult = []
    for n in range(N):
      for f in range(F):
        result = []
        for height in range(0, H, conv_param["stride"]):
          rows = []
          for width in range(0,W, conv_param["stride"]):
              # print(f"w[0][0] : {w[0,0]}")
              xWithC = paddedX[n]
              # print(f"xWithC.shape : {xWithC.shape}")
              weightWithCHannels = w[f]
              # s = np.sum(paddedX[height: height + HH, width:width + WW] * w[0][0])
              s = np.sum(xWithC[:,height: height + HH, width:width + WW] * weightWithCHannels)
              s += b[f]
              rows.append(s)
              
              
          rows = np.array([rows])
          # print(f"row.shape : {rows.shape}")
          result.append(rows)
        Onechannel = np.vstack(result)
        # print(f"oneCHannel.shape : {Onechannel.shape}")
        nresult.append(Onechannel)
    nresult = np.vstack(nresult)
    # print(f"nresult.shape : {nresult.shape}")

    outputHeight = 1 + (H + 2 * conv_param["pad"] - HH)/ conv_param["stride"]
    outputWidth = 1 + (W + 2 * conv_param["pad"] - WW)/ conv_param["stride"]
    # print(f"outputHeight : {outputHeight} outputWidth : {outputWidth}")
    out = nresult.reshape((N, F, int(outputHeight), int(outputWidth)))
    # print(f"out.shape : {out.shape}")
            

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b, conv_param)
    return out, cache


def conv_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a convolutional layer.

    Inputs:
    - dout: Upstream derivatives.
    - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

    Returns a tuple of:
    - dx: Gradient with respect to x
    - dw: Gradient with respect to w
    - db: Gradient with respect to b
    """
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the convolutional backward pass.                        #
    ###########################################################################
    print(f"dout.shape : {dout.shape}")
    _, _, Hout, Wout = dout.shape
    x, w, b ,conv_param = cache
    db = np.sum(dout, axis = (0,2, 3)) 
    
    N, C, H , W = x.shape
    F, C, HH, WW = w.shape
    
    dw = np.zeros((w.shape))
    pad = conv_param["pad"]
    xPadded = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), constant_values=0)

    for n in range(N):
        for f in range(F):
            for c in range(C):
                for p in range(HH):
                    for q in range(WW):
                        for i in range(Hout):
                            for j in range(Wout):
                                dw[f,c,p, q] += xPadded[n, c, i * conv_param["stride"] + p, j *  conv_param["stride"] + q] * dout[n,f, i, j]
                        
    print(f"dw.shape : {dw.shape}")

    dx_padded = np.zeros(xPadded.shape)

    for n in range(N):
      for f in range(F):
        for i in range(Hout):
          for j in range(Wout):
            for c in range(C):
              for p in range(HH):
                for q in range(WW):
                  dx_padded[n, c, i*conv_param["stride"]+p, j*conv_param["stride"]+q] += w[f, c, p, q] * dout[n, f, i, j]

    # remove padding
    dx = dx_padded[:, :, pad:-pad, pad:-pad]  # if pad > 0

    # dw = np.sum(dout * x)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def max_pool_forward_naive(x, pool_param):
    """A naive implementation of the forward pass for a max-pooling layer.

    Inputs:
    - x: Input data, of shape (N, C, H, W)
    - pool_param: dictionary with the following keys:
      - 'pool_height': The height of each pooling region
      - 'pool_width': The width of each pooling region
      - 'stride': The distance between adjacent pooling regions

    No padding is necessary here, eg you can assume:
      - (H - pool_height) % stride == 0
      - (W - pool_width) % stride == 0

    Returns a tuple of:
    - out: Output data, of shape (N, C, H', W') where H' and W' are given by
      H' = 1 + (H - pool_height) / stride
      W' = 1 + (W - pool_width) / stride
    - cache: (x, pool_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the max-pooling forward pass                            #
    ###########################################################################
    N, C, H, W = x.shape
    # print(f"N : {N} C : {C} H : {H} W : {W}")
    stride = pool_param["stride"]
    HH = pool_param["pool_height"]
    WW = pool_param["pool_width"]
    
    nresult = []
    for n in range(N):
      channelResult = []
      for c in range(C):
        result = []
        for h in range(0,H , stride):
          rows = []
          for w in range(0,W, stride):
            maxVal = np.max(x[n, c, h : h + HH, w : w + WW])
            # print(f"maxVal : {maxVal}")
            rows.append(maxVal)
          # print(f"len(rows) : {len(rows)}")
          rows = np.array([rows])
          # print(f"rows.shape : {rows.shape}")
          result.append(rows)
        # print(f"len(result) : {len(result)}")
        result = np.vstack(result)
        # print(f"result.shape : {result.shape}")
        channelResult.append(result)
      channelResult = np.vstack([channelResult])
      # print(f"channelresult.shape: {channelResult.shape}")
      nresult.append(channelResult)
    out = np.vstack([nresult])
    # print(f"out.shape : {out.shape}")
        
              
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, pool_param)
    return out, cache


def max_pool_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a max-pooling layer.

    Inputs:
    - dout: Upstream derivatives
    - cache: A tuple of (x, pool_param) as in the forward pass.

    Returns:
    - dx: Gradient with respect to x
    """
    dx = None
    ###########################################################################
    # TODO: Implement the max-pooling backward pass                           #
    ###########################################################################
    x, pool_param = cache 
    stride = pool_param["stride"]
    HH = pool_param["pool_height"]
    WW = pool_param["pool_width"]
    N, C, H ,W = x.shape

    dx = np.zeros(x.shape)
    for n in range(N):
      for c in range(C):
        for h in range(0,H , stride):
          for w in range(0,W, stride):
            maxIndex = np.argmax(x[n, c, h : h + HH, w : w + WW])
            # print(f"maxIndex : {maxIndex}")
            # slidderWindow = np.zeros((HH, WW))
            # slidderFlattened = slidderWindow.flatten()
            # slidderFlattened[maxIndex] = 1
            # slidderReshaped = slidderFlattened.reshape((HH, WW))
            # # multiplying with x to have 1 * max value in that portion of x and all rest becomes 0
            # dx[n, c,h : h + HH, w : w + WW ] += x[n, c, h : h + HH, w : w + WW] * slidderReshaped * dout[n, c, h : h + HH, w : w + WW]
            maxHIndex, maxWIndex  = np.unravel_index(maxIndex, x[n, c, h : h + HH, w : w + WW].shape)
            hOutput = 1 + (h - HH)/stride
            wOutput = 1 + (w - WW)/stride
            dx[n,c, h+maxHIndex, w + maxWIndex] += dout[n, c, int(hOutput), int(wOutput)]

    # gpt provided code 
    # x, pool_param = cache
    # N, C, H, W = x.shape
    # pool_height = pool_param['pool_height']
    # pool_width = pool_param['pool_width']
    # stride = pool_param['stride']

    # H_out = 1 + (H - pool_height) // stride
    # W_out = 1 + (W - pool_width) // stride

    # dx = np.zeros_like(x)

    # for n in range(N):
    #     for c in range(C):
    #         for h_out in range(H_out):
    #             for w_out in range(W_out):
    #                 # coordinates of current pooling window
    #                 h1 = h_out * stride
    #                 w1 = w_out * stride

    #                 # slice the pooling window from input
    #                 window = x[n, c, h1:h1+pool_height, w1:w1+pool_width]

    #                 # find the index of max in the window
    #                 max_idx = np.argmax(window)
    #                 max_h, max_w = np.unravel_index(max_idx, window.shape)

    #                 # pass the upstream gradient only to the max position
    #                 dx[n, c, h1+max_h, w1+max_w] += dout[n, c, h_out, w_out]

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def spatial_batchnorm_forward(x, gamma, beta, bn_param):
    """Computes the forward pass for spatial batch normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (C,)
    - beta: Shift parameter, of shape (C,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance. momentum=0 means that
        old information is discarded completely at every time step, while
        momentum=1 means that new information is never incorporated. The
        default of momentum=0.9 should work well in most situations.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None

    ###########################################################################
    # TODO: Implement the forward pass for spatial batch normalization.       #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    N ,C, H, W = x.shape
    # D = C * H * W 

    Xreshapped = np.reshape(x.transpose(0,2,3,1), (N * H *W ,C)) # transposing(N, H, W, C)
    output , cache = batchnorm_forward(Xreshapped,gamma, beta, bn_param)
    out = np.reshape(output, (N ,H ,W, C)).transpose(0,3,1, 2) 
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return out, cache


def spatial_batchnorm_backward(dout, cache):
    """Computes the backward pass for spatial batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (C,)
    - dbeta: Gradient with respect to shift parameter, of shape (C,)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial batch normalization.      #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    N, C, H, W = dout.shape
    doutReshapped = dout.transpose(0, 2,3, 1) #(N, H, W, C)
    batchNormInput = doutReshapped.reshape((N * H * W, C))
    dout, dgamma , dbeta = batchnorm_backward(batchNormInput, cache)
    # changing dout to (N, H, W, C)
    dout = dout.reshape((N, H, W, C))
    dx = dout.transpose(0, 3, 1, 2 )
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def spatial_groupnorm_forward(x, gamma, beta, G, gn_param):
    """Computes the forward pass for spatial group normalization.
    
    In contrast to layer normalization, group normalization splits each entry in the data into G
    contiguous pieces, which it then normalizes independently. Per-feature shifting and scaling
    are then applied to the data, in a manner identical to that of batch normalization and layer
    normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (1, C, 1, 1)
    - beta: Shift parameter, of shape (1, C, 1, 1)
    - G: Integer mumber of groups to split into, should be a divisor of C
    - gn_param: Dictionary with the following keys:
      - eps: Constant for numeric stability

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None
    eps = gn_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the forward pass for spatial group normalization.       #
    # This will be extremely similar to the layer norm implementation.        #
    # In particular, think about how you could transform the matrix so that   #
    # the bulk of the code is similar to both train-time batch normalization  #
    # and layer normalization!                                                #
    ###########################################################################
    N, C, H, W = x.shape
    # print(f"N : {N} C : {C} H : {H} W : {W}")
    # factor = N//G
    # normalizedX = np.zeros((N ,C , H, W))
    # for i in range(0, factor):
    #   mean = np.mean(x[G * i : G * (i + 1), :, :, :], axis = 1, keepdims= True)
    #   variance = np.var(x[G * i : G * (i + 1), :, :, :], axis = 1, keepdims= True)
    #   normalizedX[G * i : G * (i + 1), :, :, :] += (x[G * i : G * (i + 1), :, :, :] - mean) / (np.sqrt(variance + eps))
    # out = normalizedX * gamma + beta

    # cache = (x, mean , variance, normalizedX, gamma, beta,eps)

    group = C // G 
    xByGroup = x.reshape(N, G, group, H , W)
    mean = np.mean(xByGroup, axis = (2, 3, 4), keepdims=True)
    variance = np.var(xByGroup, axis = (2, 3, 4), keepdims = True)

    normalizedX = (xByGroup - mean)/(np.sqrt(variance + eps))

    normalizedX = normalizedX.reshape(N, C, H, W)
    out = normalizedX * gamma + beta 
    # cache = (x, mean , variance, normalizedX, gamma, beta,eps, G)
    cache = (xByGroup, normalizedX, mean, variance, gamma, beta, eps, G)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def spatial_groupnorm_backward(dout, cache):
    """Computes the backward pass for spatial group normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (1, C, 1, 1)
    - dbeta: Gradient with respect to shift parameter, of shape (1, C, 1, 1)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial group normalization.      #
    # This will be extremely similar to the layer norm implementation.        #
    ###########################################################################
    x_group, x_hat, mean, var, gamma, beta, eps, G = cache
    N, C, H, W = dout.shape
    group_size = C // G
    M = group_size * H * W  # elements per group

    # Step 1: gradients for gamma and beta
    dgamma = np.sum(dout * x_hat, axis=(0, 2, 3), keepdims=True)
    dbeta = np.sum(dout, axis=(0, 2, 3), keepdims=True)

    # Step 2: backprop through scale
    dx_hat = dout * gamma

    # Step 3: reshape into groups
    dx_hat_group = dx_hat.reshape(N, G, group_size, H, W)
    x_hat_group = x_hat.reshape(N, G, group_size, H, W)

    # Step 4: gradient with respect to variance
    dvar = np.sum(dx_hat_group * (x_group - mean) * -0.5 * (var + eps)**(-3/2),
                  axis=(2, 3, 4), keepdims=True)

    # Step 5: gradient with respect to mean
    dmean = np.sum(dx_hat_group * -1 / np.sqrt(var + eps),
                   axis=(2, 3, 4), keepdims=True) + \
            dvar * np.sum(-2 * (x_group - mean), axis=(2, 3, 4), keepdims=True) / M

    # Step 6: gradient with respect to x_group
    dx_group = dx_hat_group / np.sqrt(var + eps) + dvar * 2 * (x_group - mean) / M + dmean / M

    # Step 7: reshape back to original shape
    dx = dx_group.reshape(N, C, H, W)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta
