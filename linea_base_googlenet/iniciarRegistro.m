function carpeta = iniciarRegistro(etiqueta, scriptUsado)
% INICIARREGISTRO  Crea una carpeta NUEVA para esta corrida, con fecha y hora
% en el nombre (nunca se sobrescribe nada), empieza a guardar todo lo que se
% imprime en consola y copia el script exacto que se ejecuto.
%
%   carpeta = iniciarRegistro('v1_imagen_semilla1', 'run_v1_fiel_codigo.m')
%   -> resultados\v1_imagen_semilla1_20261202_101530\

marca = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
carpeta = fullfile('resultados', sprintf('%s_%s', etiqueta, marca));
if ~exist('resultados', 'dir'), mkdir('resultados'); end
if ~exist('cache', 'dir'), mkdir('cache'); end
mkdir(carpeta);

diary off;
diary(fullfile(carpeta, 'registro_consola.txt'));

fprintf('==============================================================\n');
fprintf('Corrida:            %s\n', etiqueta);
fprintf('Inicio:             %s\n', char(datetime('now', 'Format', 'dd/MM/yyyy HH:mm:ss')));
fprintf('Carpeta resultados: %s\n', carpeta);
fprintf('MATLAB:             %s\n', version);
fprintf('Sistema:            %s\n', computer);
try
    [st, cpu] = system('powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"');
    if st == 0, fprintf('Procesador:         %s\n', strtrim(cpu)); end
    [st, ram] = system('powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"');
    if st == 0, fprintf('RAM (GB):           %s\n', strtrim(ram)); end
catch
end
fprintf('==============================================================\n');

if nargin > 1 && exist(scriptUsado, 'file')
    copyfile(scriptUsado, fullfile(carpeta, ['script_usado_' scriptUsado]));
end
end
