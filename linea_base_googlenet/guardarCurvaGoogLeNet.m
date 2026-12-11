function guardarCurvaGoogLeNet(info, archivoPng, titulo)
% GUARDARCURVAGOOGLENET  Guarda la exactitud y la perdida de entrenamiento
% de GoogLeNet por iteracion (equivale a la Fig. 4 del articulo).
if isempty(info) || ~isfield(info, 'TrainingAccuracy')
    return
end
f = figure('Visible', 'off');
subplot(2, 1, 1);
plot(info.TrainingAccuracy, 'LineWidth', 0.8); grid on;
ylabel('Exactitud (%)'); title(titulo, 'Interpreter', 'none');
subplot(2, 1, 2);
plot(info.TrainingLoss, 'LineWidth', 0.8); grid on;
xlabel('Iteracion'); ylabel('Perdida');
exportgraphics(f, archivoPng, 'Resolution', 200);
close(f);
end
