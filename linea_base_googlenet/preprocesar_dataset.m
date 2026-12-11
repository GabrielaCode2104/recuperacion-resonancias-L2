function preprocesar_dataset(carpetaMat, carpetaSalida)
% PREPROCESAR_DATASET  Convierte los 3064 archivos .mat de Figshare en .jpg
% de 224x224x3, con exactamente el mismo procesamiento que preprocess.m de
% los autores (replicar canal, imresize, normalizar a [0,1], imwrite).
%
% Diferencias con el script original (solo de organizacion, no de calculo):
%   - Lee desde 'carpetaMat' y escribe en 'carpetaSalida' (no hay que copiar
%     archivos a mano).
%   - Nombra las imagenes 1.jpg ... 3064.jpg, por lo que ya no se necesita
%     natsortfiles para ordenarlas.
%   - Guarda label.mat (etiquetas) y pid (ID de paciente) leidos de cada .mat.
%
% Uso:  preprocesar_dataset('datos_mat', 'DATASET')

if nargin < 1, carpetaMat = 'datos_mat'; end
if nargin < 2, carpetaSalida = 'DATASET'; end
N = 3064;

if ~exist(fullfile(carpetaMat, '1.mat'), 'file')
    error('No encuentro %s. Descomprime los 4 .zip de Figshare dentro de la carpeta "%s".', ...
        fullfile(carpetaMat, '1.mat'), carpetaMat);
end
if ~exist(carpetaSalida, 'dir'), mkdir(carpetaSalida); end

label = zeros(N, 1);
pid = cell(N, 1);
for k = 1:N
    a = load(fullfile(carpetaMat, sprintf('%d.mat', k)));
    label(k) = double(a.cjdata.label);
    pid{k} = strtrim(char(a.cjdata.PID(:)'));

    % --- Procesamiento identico al de preprocess.m (autores) ---
    im = a.cjdata.image;
    im = cat(3, im, im, im);
    im = imresize(im, [224, 224]);
    s = size(im);
    imc = single(im(:));
    valMin = min(imc);
    valMax = max(imc);
    imcn = (imc - valMin) ./ (valMax - valMin);
    imNor = reshape(imcn, s);
    imwrite(imNor, fullfile(carpetaSalida, sprintf('%d.jpg', k)));
    % -----------------------------------------------------------

    if mod(k, 250) == 0
        fprintf('Preprocesadas %d de %d imagenes\n', k, N);
    end
end

save('label.mat', 'label', 'pid');
fprintf('Listo: %d imagenes en "%s". Meningioma=%d, Glioma=%d, Pituitario=%d, Pacientes=%d\n', ...
    N, carpetaSalida, sum(label == 1), sum(label == 2), sum(label == 3), numel(unique(pid)));
end
