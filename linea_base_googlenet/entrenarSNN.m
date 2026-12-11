function [dlnet, perdida] = entrenarSNN(X, Y, cfg)
% ENTRENARSNN  Entrena la red siamesa (subred 32x32 -> FC -> ReLU -> FC ->
% ReLU -> FC(2)) con perdida contrastiva, igual que main2.m de los autores.
%
%   X   : 32x32x1xN caracteristicas de GoogLeNet reordenadas
%   Y   : Nx1 categorical
%   cfg : struct con campos capas ([n1 n2]), iter, batch, lr, margin,
%         gradDecay, sqGradDecay

layers = [
    imageInputLayer([32 32 1], 'Name', 'input1', 'Normalization', 'none')
    fullyConnectedLayer(cfg.capas(1), 'Name', 'fc2', 'WeightsInitializer', 'he')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(cfg.capas(2), 'Name', 'fc3', 'WeightsInitializer', 'he')
    reluLayer('Name', 'relu3')
    fullyConnectedLayer(2, 'Name', 'fc4', 'WeightsInitializer', 'he')];

dlnet = dlnetwork(layers);

trailingAvg = [];
trailingAvgSq = [];
perdida = zeros(cfg.iter, 1);
Y = Y(:);

for iteration = 1:cfg.iter
    [X1, X2, pairLabels] = getSiameseBatch(X, Y, cfg.batch);
    dlX1 = dlarray(single(X1), 'SSCB');
    dlX2 = dlarray(single(X2), 'SSCB');

    [gradients, loss] = dlfeval(@modelGradients, dlnet, dlX1, dlX2, pairLabels, cfg.margin);
    perdida(iteration) = double(gather(extractdata(loss)));

    [dlnet.Learnables, trailingAvg, trailingAvgSq] = adamupdate(dlnet.Learnables, gradients, ...
        trailingAvg, trailingAvgSq, iteration, cfg.lr, cfg.gradDecay, cfg.sqGradDecay);
end
end
