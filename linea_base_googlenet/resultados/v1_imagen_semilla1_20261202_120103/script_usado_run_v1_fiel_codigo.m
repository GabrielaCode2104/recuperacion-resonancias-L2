%% VERSION 1 - FIEL AL CODIGO PUBLICADO POR LOS AUTORES
% Reproduce lo que hacen main1.m + main2.m + mAP_retrival.m, corrigiendo
% SOLO lo que impide que se ejecuten o que da resultados sin sentido:
%   1. YTrain2 = trainingLabels1  ->  se usan las etiquetas del pliegue 2.
%   2. main2.m no definia YTrain/YTest  ->  se definen por pliegue.
%   3. mAP_retrival.m nunca hacia testIdx = t (siempre la misma consulta)
%      y usaba countEachLabel sobre una matriz  ->  corregido.
%   4. Se fija una semilla (rng) para que el experimento sea repetible.
%   5. Los 5 pliegues se recorren en un ciclo (el original solo hacia el 1).
%
% Se CONSERVA el comportamiento original:
%   - main1.m entrena GoogLeNet 5 veces sobrescribiendo "net", asi que las
%     caracteristicas de TODOS los pliegues salen de la red entrenada con el
%     conjunto de entrenamiento del pliegue 5. Aqui se entrena esa red una
%     sola vez (el resultado es el mismo y ahorra ~4 entrenamientos).
%     OJO: en los pliegues 1-4 la red ya vio las imagenes de consulta.
%   - GoogLeNet: Adam, lr 3e-4, mini-batch 20, 10 epocas (no 15).
%   - SNN para Prec@10 (main2.m): 400-200-2, 200 iter, batch 50, lr 2e-4.
%   - SNN para mAP (mAP_retrival.m): 400-100-2, 800 iter, batch 50, lr 1e-4.
%   - Particion aleatoria por imagen.
%
% REGISTRO: cada ejecucion crea resultados\v1_imagen_semillaN_FECHA_HORA\
% con la consola completa, el script usado, las figuras y los resultados, y
% agrega una fila a bitacora_experimentos.csv. Nada se sobrescribe.
% La GoogLeNet entrenada se guarda en cache\ y se reutiliza si se repite la
% corrida con la misma semilla (queda anotado en el registro).

clear; clc; close all;

semilla     = 1;            % cambia a 2, 3... para repetir con otra particion
carpetaImg  = 'DATASET';
nota        = '';           % texto libre para la bitacora (opcional)

tInicio = tic;
carpeta = iniciarRegistro(sprintf('v1_imagen_semilla%d', semilla), 'run_v1_fiel_codigo.m');
fprintf('VERSION 1 (fiel al codigo) - semilla %d\n', semilla);

load('label.mat', 'label');
label = label(:);
Y = categorical(label);
N = numel(label);

idx = construirPliegues(label, 'imagen', semilla);

%% 1) GoogLeNet entrenada con el conjunto de entrenamiento del pliegue 5
archivoRed = fullfile('cache', sprintf('v1_googlenet_semilla%d.mat', semilla));
archivoViejo = sprintf('v1_googlenet_semilla%d.mat', semilla);   % ubicacion de la version anterior
if ~exist(archivoRed, 'file') && exist(archivoViejo, 'file')
    movefile(archivoViejo, archivoRed);
end

if exist(archivoRed, 'file')
    d = dir(archivoRed);
    fprintf('GoogLeNet REUTILIZADA de %s (entrenada el %s)\n', archivoRed, d.date);
    S = load(archivoRed);
    Fall = S.Fall;  accVal5 = S.accVal5;
    if isfield(S, 'info'), info = S.info; else, info = []; end
    if isfield(S, 'minGoogLeNet'), minGoogLeNet = S.minGoogLeNet; else, minGoogLeNet = NaN; end
else
    imds = crearDatastore(carpetaImg, Y);
    imdsTrain5 = subset(imds, find(idx ~= 5));
    imdsTest5  = subset(imds, find(idx == 5));

    opciones = trainingOptions('adam', ...
        'MiniBatchSize', 20, ...
        'MaxEpochs', 10, ...
        'InitialLearnRate', 3e-4, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', true, 'VerboseFrequency', 50, ...
        'Plots', 'training-progress');

    rng(semilla, 'twister');
    t0 = tic;
    [net, info] = trainNetwork(imdsTrain5, cargarGoogLeNet('googlenet.mat'), opciones);
    minGoogLeNet = toc(t0) / 60;
    fprintf('GoogLeNet entrenada en %.1f min\n', minGoogLeNet);

    accVal5 = mean(classify(net, imdsTest5) == imdsTest5.Labels);

    % Capa de caracteristicas usada por los autores
    Fall = activations(net, imds, 'pool5-7x7_s1', 'MiniBatchSize', 64, 'OutputAs', 'columns');
    save(archivoRed, 'net', 'Fall', 'idx', 'accVal5', 'info', 'minGoogLeNet', '-v7.3');
end
fprintf('Exactitud de clasificacion de GoogLeNet en el pliegue 5: %.2f %%\n', 100 * accVal5);
guardarCurvaGoogLeNet(info, fullfile(carpeta, 'googlenet_entrenamiento.png'), ...
    sprintf('V1 GoogLeNet (entrenamiento pliegue 5) - semilla %d', semilla));
Xall = reshape(Fall, 32, 32, 1, []);   % igual que el reshape a [32,32] de main1.m

%% 2) SNN por pliegue
cfgP10 = struct('capas', [400 200], 'iter', 200, 'batch', 50, 'lr', 2e-4, ...
    'margin', 0.2, 'gradDecay', 0.9, 'sqGradDecay', 0.99);   % main2.m
cfgMAP = struct('capas', [400 100], 'iter', 800, 'batch', 50, 'lr', 1e-4, ...
    'margin', 0.2, 'gradDecay', 0.9, 'sqGradDecay', 0.99);   % mAP_retrival.m
fprintf('SNN main2:        %s\n', jsonencode(cfgP10));
fprintf('SNN mAP_retrival: %s\n', jsonencode(cfgMAP));

P10_A = zeros(N, 1); AP_A = zeros(N, 1);   % SNN de main2.m
P10_B = zeros(N, 1); AP_B = zeros(N, 1);   % SNN de mAP_retrival.m

for k = 1:5
    tr = (idx ~= k);  te = (idx == k);
    fprintf('\n--- Pliegue %d: base %d imagenes, consultas %d ---\n', k, sum(tr), sum(te));

    rng(semilla * 100 + k, 'twister');
    [snnA, perdA] = entrenarSNN(Xall(:, :, :, tr), Y(tr), cfgP10);
    Fdb = proyectarSNN(snnA, Xall(:, :, :, tr));
    Fq  = proyectarSNN(snnA, Xall(:, :, :, te));
    [P10_A(te), AP_A(te)] = evaluarRecuperacion(Fq, Y(te), Fdb, Y(tr));
    guardarFiguras(Fq, Y(te), perdA, fullfile(carpeta, sprintf('pliegue%d_snnMain2', k)), ...
        sprintf('V1 pliegue %d - SNN main2', k));

    rng(semilla * 100 + 50 + k, 'twister');
    [snnB, perdB] = entrenarSNN(Xall(:, :, :, tr), Y(tr), cfgMAP);
    Fdb = proyectarSNN(snnB, Xall(:, :, :, tr));
    Fq  = proyectarSNN(snnB, Xall(:, :, :, te));
    [P10_B(te), AP_B(te)] = evaluarRecuperacion(Fq, Y(te), Fdb, Y(tr));
    guardarFiguras(Fq, Y(te), perdB, fullfile(carpeta, sprintf('pliegue%d_snnMAP', k)), ...
        sprintf('V1 pliegue %d - SNN mAP_retrival', k));

    fprintf('Pliegue %d -> Prec@10 (SNN main2) = %.2f %%   mAP (SNN mAP_retrival) = %.2f %%\n', ...
        k, 100 * mean(P10_A(te)), 100 * mean(AP_B(te)));
end

%% 3) Resultados
fprintf('\nExactitud de GoogLeNet en el pliegue 5: %.2f %% (articulo: ~96 %%)\n', 100 * accVal5);

% Como lo reportan los autores: Prec@10 de main2.m y mAP de mAP_retrival.m
R.autores = resumirResultados('V1 - como los autores (Prec@10 de main2, mAP de mAP_retrival)', ...
    Y, P10_A, AP_B, idx);
% Para transparencia: ambas metricas con cada SNN
R.snnMain2 = resumirResultados('V1 - ambas metricas con la SNN de main2 (400-200, 200 it)', ...
    Y, P10_A, AP_A, idx);
R.snnMAP   = resumirResultados('V1 - ambas metricas con la SNN de mAP_retrival (400-100, 800 it)', ...
    Y, P10_B, AP_B, idx);
% Solo el pliegue 5 (el unico sin fuga de datos en esta version)
m5 = (idx == 5);
fprintf('\nSolo pliegue 5 (sin fuga): Prec@10 = %.2f %%   mAP = %.2f %%\n', ...
    100 * mean(P10_A(m5)), 100 * mean(AP_B(m5)));

minTotal = toc(tInicio) / 60;
fprintf('\nTiempo total de esta corrida: %.1f min (GoogLeNet: %.1f min)\n', minTotal, minGoogLeNet);

save(fullfile(carpeta, 'resultados.mat'), 'R', 'idx', 'P10_A', 'AP_A', 'P10_B', 'AP_B', ...
    'accVal5', 'cfgP10', 'cfgMAP', 'semilla', 'minTotal', 'minGoogLeNet');
registrarBitacora('V1 fiel al codigo', 'imagen', semilla, R.autores, accVal5, minTotal, carpeta, nota);
fprintf('Todo guardado en: %s\n', carpeta);
diary off;
