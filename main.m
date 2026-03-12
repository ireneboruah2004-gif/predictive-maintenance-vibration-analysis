%% MAIN.M  —  Predictive Maintenance Using Vibration Analysis
%  End-to-end pipeline:
%    1. Generate / load synthetic vibration data
%    2. Extract time- and frequency-domain features
%    3. Train a multi-class classifier
%    4. Evaluate with cross-validation & diagnostic plots
%    5. Predict the condition of a new (unseen) signal
%
%  Run this script from the project root folder.
%  Required toolboxes: Signal Processing, Statistics & Machine Learning.
%  -----------------------------------------------------------------------

clc; clear; close all;
addpath('utils');            % custom knnPredict, calcKurtosis, etc.
rng(42, 'twister');          % reproducibility

%% ===== Configuration ====================================================
Fs                  = 12000;    % Sampling frequency (Hz)
signalDuration      = 1;        % Signal length (seconds)
numSamplesPerClass  = 300;      % Signals per health class
modelK              = 5;        % k-NN neighbours

%% ===== Step 1 — Generate Synthetic Data =================================
fprintf('\n========== STEP 1: Data Generation ==========\n');
dataFile = fullfile('data', 'vibration_data.mat');
if isfile(dataFile)
    fprintf('Loading existing data from %s ...\n', dataFile);
    load(dataFile, 'rawData');
else
    rawData = generateSyntheticData(numSamplesPerClass, Fs, signalDuration);
    save(dataFile, 'rawData');
    fprintf('Saved raw data to %s\n', dataFile);
end
disp(rawData(1:5, :));

%% ===== Step 2 — Feature Extraction ======================================
fprintf('\n========== STEP 2: Feature Extraction ==========\n');
featureTable = extractFeatures(rawData, Fs);
disp(featureTable(1:5, :));

% Save features
writetable(featureTable, fullfile('data', 'features.csv'));
fprintf('Feature table saved to data/features.csv\n');

%% ===== Step 3 — Train / Test Split + Model Training =====================
fprintf('\n========== STEP 3: Model Training ==========\n');

% Manual stratified 80/20 split
classNames = categories(featureTable.Label);
trainRows = false(height(featureTable), 1);
for c = 1:numel(classNames)
    idx = find(featureTable.Label == classNames{c});
    idx = idx(randperm(numel(idx)));           % shuffle
    nTrain = round(0.8 * numel(idx));
    trainRows(idx(1:nTrain)) = true;
end
trainFeatures = featureTable(trainRows, :);
testFeatures  = featureTable(~trainRows, :);

fprintf('Training samples: %d  |  Test samples: %d\n', ...
    height(trainFeatures), height(testFeatures));

[trainedModel, trainAcc] = trainModel(trainFeatures, modelK);

% Save model
save(fullfile('models', 'trained_model.mat'), 'trainedModel');
fprintf('Model saved to models/trained_model.mat\n');

%% ===== Step 4 — Evaluation =============================================
fprintf('\n========== STEP 4: Evaluation ==========\n');

% Test-set accuracy
Xtest = table2array(testFeatures(:, 1:end-1));
Ytest = testFeatures.Label;
Ypred = knnPredict(trainedModel, Xtest);
testAcc = sum(Ypred == Ytest) / numel(Ytest) * 100;
fprintf('Test-set accuracy: %.2f%%\n', testAcc);

% Full evaluation with cross-validation & plots on training data
evaluateModel(trainedModel, trainFeatures, 'results');

%% ===== Step 5 — Predict on a New Signal ================================
fprintf('\n========== STEP 5: Prediction Demo ==========\n');

% Pick a random test signal
testIndices = find(~trainRows);
demoIdx     = testIndices(randi(numel(testIndices)));
demoSignal  = rawData.Signal{demoIdx};
trueLabel   = rawData.Label(demoIdx);

result = predictCondition(trainedModel, demoSignal, Fs);
fprintf('True label : %s\n', string(trueLabel));
fprintf('Predicted  : %s\n', string(result.label));

%% ===== Step 6 — Visualise a Sample Signal ===============================
fprintf('\n========== STEP 6: Signal Visualisation ==========\n');
t = (0:length(demoSignal)-1) / Fs;
fig = figure('Name', 'Demo Signal', 'Visible', 'off');

subplot(2,1,1);
plot(t, demoSignal);
xlabel('Time (s)'); ylabel('Amplitude');
title(sprintf('Raw Signal — True: %s | Predicted: %s', ...
    string(trueLabel), string(result.label)));
grid on;

procSig = preprocessSignal(demoSignal, Fs);
subplot(2,1,2);
N = length(procSig);
Y = fft(procSig);
P2 = abs(Y/N);
P1 = P2(1:floor(N/2)+1);
P1(2:end-1) = 2*P1(2:end-1);
f = Fs*(0:floor(N/2))/N;
plot(f, P1);
xlabel('Frequency (Hz)'); ylabel('|P1(f)|');
title('Single-Sided Amplitude Spectrum');
grid on;

saveas(fig, fullfile('results', 'demo_signal.png'));
fprintf('Saved demo_signal.png\n');
close(fig);

%% ===== Step 7 — Compare Multiple Models ================================
fprintf('\n========== STEP 7: Model Comparison ==========\n');
compResults = compareModels(featureTable);
disp(compResults);

%% ===== Step 8 — Summary Figure =========================================
fprintf('\n========== STEP 8: Summary Figure ==========\n');
generateSummaryFigure(rawData, featureTable, trainedModel, Fs);

fprintf('\n========== PIPELINE COMPLETE ==========\n');
fprintf('All outputs saved in: data/, models/, results/\n');
fprintf('Open results/ to see all figures and CSV files.\n');
