function idx = construirPliegues(label, modo, semilla, archivoCvind)
% CONSTRUIRPLIEGUES  Devuelve un vector idx (Nx1) con el numero de pliegue
% (1..5) de cada imagen.
%
%   modo = 'imagen'   -> 5 pliegues estratificados al azar por imagen, como
%                        crossvalind('Kfold',label,5) del codigo original,
%                        pero con semilla fija para que sea repetible.
%                        (cvpartition hace lo mismo y no requiere el
%                        Bioinformatics Toolbox).
%   modo = 'paciente' -> usa cvind.mat de Figshare: ningun paciente aparece
%                        en dos pliegues (evaluacion mas rigurosa).

if nargin < 4, archivoCvind = 'cvind.mat'; end
label = label(:);

switch lower(modo)
    case 'imagen'
        rng(semilla, 'twister');
        c = cvpartition(categorical(label), 'KFold', 5);
        idx = zeros(numel(label), 1);
        for k = 1:5
            idx(test(c, k)) = k;
        end
    case 'paciente'
        if ~exist(archivoCvind, 'file')
            error('No encuentro %s (viene con el dataset de Figshare).', archivoCvind);
        end
        S = load(archivoCvind);
        idx = double(S.cvind(:));
        if numel(idx) ~= numel(label)
            error('cvind.mat tiene %d elementos y label.mat %d.', numel(idx), numel(label));
        end
    otherwise
        error('modo debe ser ''imagen'' o ''paciente''.');
end

for k = 1:5
    fprintf('Pliegue %d: %4d imagenes de consulta (M=%d, G=%d, P=%d)\n', k, sum(idx == k), ...
        sum(idx == k & label == 1), sum(idx == k & label == 2), sum(idx == k & label == 3));
end
end
