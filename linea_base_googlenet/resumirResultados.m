function R = resumirResultados(titulo, Y, P10, AP, idx)
% RESUMIRRESULTADOS  Imprime mAP y Prec@10 por clase, global y por pliegue
% (en %), en el mismo formato que la Tabla 6 del articulo.

Y = Y(:); P10 = P10(:); AP = AP(:); idx = idx(:);
clases = {'1', '2', '3'};
nombres = {'Meningioma', 'Glioma', 'Pituitario'};

fprintf('\n===== %s =====\n', titulo);
R = struct();
for c = 1:3
    m = (Y == clases{c});
    R.mAP(c) = 100 * mean(AP(m));
    R.P10(c) = 100 * mean(P10(m));
    fprintf('%-11s  mAP = %6.2f %%   Prec@10 = %6.2f %%\n', nombres{c}, R.mAP(c), R.P10(c));
end
R.mAP(4) = 100 * mean(AP);
R.P10(4) = 100 * mean(P10);
fprintf('%-11s  mAP = %6.2f %%   Prec@10 = %6.2f %%\n', 'GLOBAL', R.mAP(4), R.P10(4));

mapPl = zeros(1, 5); p10Pl = zeros(1, 5);
for k = 1:5
    mapPl(k) = 100 * mean(AP(idx == k));
    p10Pl(k) = 100 * mean(P10(idx == k));
end
R.mAP_pliegues = mapPl;
R.P10_pliegues = p10Pl;
fprintf('Por pliegue  mAP: %s\n', sprintf('%6.2f ', mapPl));
fprintf('Por pliegue  P@10: %s\n', sprintf('%6.2f ', p10Pl));
fprintf('Media +- DE entre pliegues: mAP = %.2f +- %.2f   Prec@10 = %.2f +- %.2f\n', ...
    mean(mapPl), std(mapPl), mean(p10Pl), std(p10Pl));
fprintf('Articulo (Tabla 6): mAP 93.8 / 98.8 / 98.7 / 97.6   Prec@10 93.5 / 98.1 / 98.4 / 97.3\n');
end
