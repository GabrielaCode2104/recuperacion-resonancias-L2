function imds = crearDatastore(carpeta, Y)
% CREARDATASTORE  imageDatastore con 1.jpg ... N.jpg en orden y sus etiquetas.
N = numel(Y);
archivos = cell(N, 1);
for k = 1:N
    archivos{k} = fullfile(carpeta, sprintf('%d.jpg', k));
end
if ~exist(archivos{1}, 'file') || ~exist(archivos{end}, 'file')
    error('No encuentro las imagenes en "%s". Ejecuta primero preprocesar_dataset.', carpeta);
end
imds = imageDatastore(archivos, 'Labels', Y(:));
end
