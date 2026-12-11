function lgraph = cargarGoogLeNet(archivo)
% CARGARGOOGLENET  Devuelve la GoogLeNet modificada a 3 clases.
% Primero intenta usar la red que publicaron los autores (googlenet.mat,
% variable lgraph_1), que es la que usa main1.m. Si no existe, la construye
% desde el paquete de soporte de MATLAB con el mismo cambio que describe el
% articulo: nueva capa totalmente conectada de 3 salidas con factor de
% aprendizaje 10, nueva capa de clasificacion.

if nargin < 1, archivo = 'googlenet.mat'; end

if exist(archivo, 'file')
    S = load(archivo);
    if isfield(S, 'lgraph_1')
        lgraph = S.lgraph_1;
        fprintf('Usando la GoogLeNet de los autores (%s, lgraph_1).\n', archivo);
        return
    end
    warning('%s no contiene lgraph_1 (variables: %s). Se construira desde el paquete de soporte.', ...
        archivo, strjoin(fieldnames(S), ', '));
end

net = googlenet;   % requiere "Deep Learning Toolbox Model for GoogLeNet Network"
lgraph = layerGraph(net);
nuevaFC = fullyConnectedLayer(3, 'Name', 'fc_3clases', ...
    'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10);
lgraph = replaceLayer(lgraph, 'loss3-classifier', nuevaFC);
lgraph = replaceLayer(lgraph, 'output', classificationLayer('Name', 'salida_3clases'));
fprintf('GoogLeNet construida desde el paquete de soporte.\n');
end
