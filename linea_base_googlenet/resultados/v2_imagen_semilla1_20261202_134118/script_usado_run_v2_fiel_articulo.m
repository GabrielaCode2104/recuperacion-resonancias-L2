%% VERSION 2 - FIEL AL ARTICULO (Deepak & Ameer, 2020, Tabla 5)
% Diferencias con el codigo publicado:
%   - Se entrena UNA GoogLeNet POR PLIEGUE, solo con los 4 pliegues de
%     entrenamiento, y con ella se extraen las caracteristicas de ese pliegue
%     (sin fuga de datos).
%   - Hiperparametros de la Tabla 5:
%       GoogLeNet: Adam, lr 0.0003, mini-batch 20, 15 epocas, factor 10.
%       SNN: 400-200-2, contrastiva con margen 0.2, Adam, lr 0.0001,
%            gradient decay 0.9, 600 iteraciones, mini-batch 15.
%   - La MISMA SNN se usa para calcular Prec@10 y mAP.
%   - Ademas calcula dos referencias de la Seccion 4.5: recuperacion sin
%     reducir dimension (1024-D) y con PCA a 2-D.
%
% REGISTRO: cada ejecucion crea resultados\v2_<particion>_semillaN_FECHA_HORA\
% con la consola completa, el script usado, las curvas de cada GoogLeNet,
% las figuras de cada pliegue y los resultados, y agrega una fila por metodo
% a bitacora_experimentos.csv. Nada se sobrescribe.
% Las GoogLeNet entrenadas se guardan en cache\ por pliegue: si se corta la
% luz o se cierra MATLAB, al volver a ejecutar se reutilizan los pliegues
% terminados (queda anotado en el registro).

clear; clc; close all;

semilla    = 1;          % cambia a 2, 3... para repetir con otra particion
modo       = 'imagen';   % 'imagen' (como el articulo) o 'paciente' (cvind.mat, mas riguroso)
carpetaImg = 'DATASET';
nota       = '';         % texto libre para la bitacora (opcional)

tInicio = tic;
carpeta = iniciarRegistro(sprintf('v2_%s_semilla%d', modo, semilla), 'run_v2_fiel_articulo.m');
fprintf('VERSION 2 (fiel al articulo) - particion por %s - semilla %d\n', modo, semilla);

load('label.mat', 'label');
label = label(:);
Y = categorical(label);
N = numel(label);

idx  = construirPliegues(label, modo, semilla);
imds = crearDatastore(carpetaImg, Y);

opciones = trainingOptions('adam', ...
    'MiniBatchSize', 20, ...
    'MaxEpochs', 15, ...
    'InitialLearnRate', 3e-4, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', true, 'VerboseFrequency', 50, ...
    'Plots', 'training-progress');

cfgSNN = struct('capas', [400 200], 'iter', 600, 'batch', 15, 'lr', 1e-4, ...
    'margin', 0.2, 'gradDecay', 0.9, 'sqGradDecay', 0.99);
fprintf('GoogLeNet: adam, lr 3e-4, batch 20, 15 epocas\n');
fprintf('SNN: %s\n', jsonencode(cfgSNN));

P10 = zeros(N, 1);  AP = zeros(N, 1);         % SNN (metodo propuesto)
P10_1024 = zeros(N, 1); AP_1024 = zeros(N, 1); % sin reduccion
P10_pca = zeros(N, 1);  AP_pca = zeros(N, 1);  % PCA 2-D
acc = zeros(1, 5);  minGoogLeNet = nan(1, 5);  segSNN = zeros(1, 5);

for k = 1:5
    tr = (idx ~= k);  te = (idx == k);
    fprintf('\n=========== Pliegue %d: base %d, consultas %d ===========\n', k, sum(tr), sum(te));
    archivoPl = fullfile('cache', sprintf('v2_%s_semilla%d_pliegue%d.mat', modo, semilla, k));
    archivoViejo = sprintf('v2_%s_semilla%d_pliegue%d.mat', modo, semilla, k);
    if ~exist(archivoPl, 'file') && exist(archivoViejo, 'file')
        movefile(archivoViejo, archivoPl);
    end

    %% 1) GoogLeNet del pliegue k (o reutilizarla si ya se entreno)
    if exist(archivoPl, 'file')
        d = dir(archivoPl);
        fprintf('GoogLeNet del pliegue %d REUTILIZADA de %s (entrenada el %s)\n', k, archivoPl, d.date);
        S = load(archivoPl);
        Ftr = S.Ftr;  Fte = S.Fte;  accK = S.accK;
        if isfield(S, 'info'), info = S.info; else, info = []; end
        if isfield(S, 'minK'), minGoogLeNet(k) = S.minK; end
    else
        imdsTr = subset(imds, find(tr));
        imdsTe = subset(imds, find(te));
        rng(semilla * 10 + k, 'twister');
        t0 = tic;
        [net, info] = trainNetwork(imdsTr, cargarGoogLeNet('googlenet.mat'), opciones);
        minK = toc(t0) / 60;
        minGoogLeNet(k) = minK;
        fprintf('GoogLeNet del pliegue %d entrenada en %.1f min\n', k, minK);

        accK = mean(classify(net, imdsTe) == imdsTe.Labels);
        Ftr = activations(net, imdsTr, 'pool5-7x7_s1', 'MiniBatchSize', 64, 'OutputAs', 'columns');
        Fte = activations(net, imdsTe, 'pool5-7x7_s1', 'MiniBatchSize', 64, 'OutputAs', 'columns');
        save(archivoPl, 'Ftr', 'Fte', 'accK', 'info', 'minK', '-v7.3');
        clear net
    end
    acc(k) = accK;
    fprintf('Exactitud de clasificacion de GoogLeNet en el pliegue %d: %.2f %%\n', k, 100 * accK);
    guardarCurvaGoogLeNet(info, fullfile(carpeta, sprintf('pliegue%d_googlenet_entrenamiento.png', k)), ...
        sprintf('V2 GoogLeNet pliegue %d - %s - semilla %d', k, modo, semilla));

    Ftr = double(Ftr);  Fte = double(Fte);
    Xtr = reshape(Ftr, 32, 32, 1, []);
    Xte = reshape(Fte, 32, 32, 1, []);

    %% 2) SNN y recuperacion en 2-D
    rng(semilla * 100 + k, 'twister');
    t0 = tic;
    [snn, perd] = entrenarSNN(Xtr, Y(tr), cfgSNN);
    segSNN(k) = toc(t0);
    Fdb = proyectarSNN(snn, Xtr);
    Fq  = proyectarSNN(snn, Xte);
    [P10(te), AP(te)] = evaluarRecuperacion(Fq, Y(te), Fdb, Y(tr));
    guardarFiguras(Fq, Y(te), perd, fullfile(carpeta, sprintf('pliegue%d_snn', k)), ...
        sprintf('V2 pliegue %d - espacio 2-D de la SNN', k));
    fprintf('SNN entrenada en %.1f s -> Prec@10 = %.2f %%   mAP = %.2f %%\n', ...
        segSNN(k), 100 * mean(P10(te)), 100 * mean(AP(te)));

    %% 3) Referencias (Seccion 4.5): sin reduccion y PCA 2-D
    [P10_1024(te), AP_1024(te)] = evaluarRecuperacion(Fte, Y(te), Ftr, Y(tr));
    mu = mean(Ftr, 2);
    coef = pca(Ftr');                      % componentes principales de la base
    W = coef(:, 1:2);
    [P10_pca(te), AP_pca(te)] = evaluarRecuperacion(W' * (Fte - mu), Y(te), W' * (Ftr - mu), Y(tr));
end

%% 4) Resultados finales
fprintf('\nExactitud de GoogLeNet por pliegue: %s  (media %.2f %%; articulo ~96 %%)\n', ...
    sprintf('%.2f ', 100 * acc), 100 * mean(acc));
fprintf('Minutos de entrenamiento GoogLeNet por pliegue: %s\n', sprintf('%.1f ', minGoogLeNet));
fprintf('Segundos de entrenamiento SNN por pliegue: %s\n', sprintf('%.1f ', segSNN));
R.snn  = resumirResultados(['V2 - GoogLeNet + SNN (metodo propuesto), particion por ' modo], Y, P10, AP, idx);
R.sin  = resumirResultados('V2 - referencia: GoogLeNet 1024-D sin reduccion', Y, P10_1024, AP_1024, idx);
R.pca  = resumirResultados('V2 - referencia: GoogLeNet + PCA 2-D (Tabla 8)', Y, P10_pca, AP_pca, idx);
R.acc = acc;

minTotal = toc(tInicio) / 60;
fprintf('\nTiempo total de esta corrida: %.1f min\n', minTotal);

save(fullfile(carpeta, 'resultados.mat'), 'R', 'idx', 'P10', 'AP', ...
    'P10_1024', 'AP_1024', 'P10_pca', 'AP_pca', 'acc', 'cfgSNN', 'semilla', 'modo', ...
    'minGoogLeNet', 'segSNN', 'minTotal');
registrarBitacora('V2 fiel al articulo - SNN', modo, semilla, R.snn, mean(acc), minTotal, carpeta, nota);
registrarBitacora('V2 referencia - 1024-D sin reduccion', modo, semilla, R.sin, mean(acc), minTotal, carpeta, nota);
registrarBitacora('V2 referencia - PCA 2-D', modo, semilla, R.pca, mean(acc), minTotal, carpeta, nota);
fprintf('Todo guardado en: %s\n', carpeta);
diary off;
