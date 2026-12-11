function [p10, ap] = evaluarRecuperacion(Fq, Yq, Fdb, Ydb)
% EVALUARRECUPERACION  Prec@10 y AP de cada imagen de consulta.
%
%   Fq  : d x Nq  caracteristicas de las consultas (pliegue de prueba)
%   Fdb : d x Nd  caracteristicas de la base de datos (pliegues de entrenamiento)
%   Yq, Ydb : etiquetas categorical
%
% Definiciones iguales a las del articulo (ecs. 7-9) y a los scripts de los
% autores: distancia euclidiana; Prec@10 = relevantes entre los 10 primeros
% / 10; AP = promedio de la precision en cada posicion donde aparece una
% imagen relevante (se recorre toda la base). Devuelve valores en [0,1].

Yq = Yq(:);
Ydb = Ydb(:);
Nq = size(Fq, 2);

% Distancias euclidianas Nq x Nd
D = sqrt(max(sum(Fq.^2, 1)' + sum(Fdb.^2, 1) - 2 * (Fq' * Fdb), 0));

p10 = zeros(Nq, 1);
ap = zeros(Nq, 1);
for q = 1:Nq
    [~, orden] = sort(D(q, :), 'ascend');
    rel = (Ydb(orden) == Yq(q));
    p10(q) = mean(rel(1:10));
    pos = find(rel);
    ap(q) = mean((1:numel(pos))' ./ pos(:));
end
end
