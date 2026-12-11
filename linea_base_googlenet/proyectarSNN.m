function F = proyectarSNN(dlnet, X)
% PROYECTARSNN  Pasa X (32x32x1xN) por la subred siamesa y devuelve 2xN.
F = extractdata(predict(dlnet, dlarray(single(X), 'SSCB')));
F = double(gather(F));
end
