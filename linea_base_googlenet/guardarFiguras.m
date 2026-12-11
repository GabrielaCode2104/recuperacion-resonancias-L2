function guardarFiguras(F, Y, perdida, prefijo, titulo)
% GUARDARFIGURAS  Guarda el espacio 2-D de la SNN (como la Fig. 5 del
% articulo: * meningioma, o glioma, x pituitario) y la curva de perdida.

f = figure('Visible', 'off');
gscatter(F(1, :)', F(2, :)', Y(:), 'rbg', '*ox', 5);
legend({'Meningioma', 'Glioma', 'Pituitario'}, 'Location', 'eastoutside');
xlabel('Caracteristica 1'); ylabel('Caracteristica 2');
title(titulo, 'Interpreter', 'none');
exportgraphics(f, [prefijo '_espacio2D.png'], 'Resolution', 200);
close(f);

f = figure('Visible', 'off');
plot(perdida, 'LineWidth', 1);
xlabel('Iteracion'); ylabel('Perdida contrastiva');
title(titulo, 'Interpreter', 'none'); grid on;
exportgraphics(f, [prefijo '_perdida.png'], 'Resolution', 200);
close(f);
end
