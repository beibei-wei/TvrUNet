%% Ablation study: three grouped bar charts
clear; clc; close all;

excel_file = "xxx.xlsx";

%% 1. Read sheet n
data_n = readmatrix(excel_file, 'Sheet', 'n');
x_n   = data_n(:, 3);    % 第3列：n
AG_n  = data_n(:, 6);
VIF_n = data_n(:, 9);
Q_n   = data_n(:, 10);

%% 2. Read sheet L
data_L = readmatrix(excel_file, 'Sheet', 'L');
x_L   = data_L(:, 4);    % 第4列：L
AG_L  = data_L(:, 6);
VIF_L = data_L(:, 9);
Q_L   = data_L(:, 10);

%% 3. Read sheet alpha
data_a = readmatrix(excel_file, 'Sheet', 'alpha');
x_a   = data_a(:, 5);    % 第5列：alpha
AG_a  = data_a(:, 6);
VIF_a = data_a(:, 9);
Q_a   = data_a(:, 10);

%% 4. Organize data
x = 1:5;

% 每一行对应参数取值 1,2,3,4,5
% 每一列对应 n, L, alpha
AG_data  = [AG_n,  AG_L,  AG_a];
VIF_data = [VIF_n, VIF_L, VIF_a];
Q_data   = [Q_n,   Q_L,   Q_a];

allData = {AG_data, VIF_data, Q_data};
metricNames = {'AG', 'VIF', 'Q_{ab/f}'};

% y轴范围，可根据实际数据微调
ylimMat = [
    3.5 3.9;      % AG
    0.8 1.1;      % VIF
    0.55 0.75     % Qabf
];

%% 5. Color settings
% RGB:
% R:168 G:218 B:219
% R:069 G:123 B:157
% R:029 G:053 B:087

color_n     = [168 218 219] / 255;   % #A8DADB
color_L     = [069 123 157] / 255;   % #457B9D
color_alpha = [029 053 087] / 255;   % #1D3557

%% 6. Plot
figure('Color', 'w', ...
       'Renderer', 'painters', ...
       'Position', [100 100 1200 380]);

t = tiledlayout(1, 3, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

for i = 1:3

    nexttile;

    Y = allData{i};

    b = bar(x, Y, ...
        'grouped', ...
        'BarWidth', 0.75);

    % n
    b(1).FaceColor = color_n;
    b(1).EdgeColor = 'none';
    b(1).FaceAlpha = 0.90;

    % L
    b(2).FaceColor = color_L;
    b(2).EdgeColor = 'none';
    b(2).FaceAlpha = 0.90;

    % alpha
    b(3).FaceColor = color_alpha;
    b(3).EdgeColor = 'none';
    b(3).FaceAlpha = 0.90;

    %% Axis setting
    box on;
    grid on;

    ax = gca;
    ax.GridLineStyle = ':';
    ax.GridAlpha = 0.25;
    ax.FontName = 'Times New Roman';
    ax.FontSize = 11;
    ax.LineWidth = 0.8;

    xlabel('Value', ...
        'FontName', 'Times New Roman', ...
        'FontSize', 12);

    ylabel(metricNames{i}, ...
        'FontName', 'Times New Roman', ...
        'FontSize', 12);

    title(metricNames{i}, ...
        'FontName', 'Times New Roman', ...
        'FontSize', 12, ...
        'FontWeight', 'normal');

    xticks(x);
    xticklabels({'1','2','3','4','5'});

    xlim([0.5 5.5]);
    ylim(ylimMat(i, :));

end

%% 7. Legend
lgd = legend({'n', 'L', '\alpha'}, ...
    'Orientation', 'horizontal', ...
    'FontName', 'Times New Roman', ...
    'FontSize', 11, ...
    'Box', 'off');

lgd.Layout.Tile = 'south';

%% 8. Export vector graphics
set(gcf, 'Renderer', 'painters');
set(gcf, 'PaperPositionMode', 'auto');

print(gcf, 'ablation_grouped_bar.emf', '-dmeta', '-painters');

exportgraphics(gcf, 'ablation_grouped_bar.pdf', ...
    'ContentType', 'vector', ...
    'BackgroundColor', 'white');

exportgraphics(gcf, 'ablation_grouped_bar.svg', ...
    'ContentType', 'vector', ...
    'BackgroundColor', 'white');