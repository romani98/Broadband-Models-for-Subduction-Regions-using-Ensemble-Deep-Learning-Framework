clc; clear all; close all;

% ====== Check MATLAB Version ======
requiredVersion = '9.10';  % 9.10 corresponds to R2021a

if verLessThan('matlab', requiredVersion)
    error('MATLAB R2021a or newer is required to run this script. Your current version is older.');
else
    disp(['MATLAB version check passed: ', version]);
end

% ====== User Inputs ======
Mw = 7.5;  % moment magnitude
Vs30 = 760;  % in m/s
Rrup = 45;  % in km
Ztor = 5;  % in km 
I_N = 0;  % 0 for Interplate or 1 for Intraplate

Sa_input = [0.024887 0.0249502 0.02518123 0.02552876 0.02768892 0.03264153 0.04135079 0.06406053 ...
            0.08655219 0.05472657 0.06864452 0.0532326 0.04615656 0.03755867 0.04479957 0.04130517 ...
            0.02382786 0.01069341 0.005145382 0.004052398 0.003283408 0.003008854 0.002578753 ...
            0.002013999 0.001630965]; % physics-based low frequency spectra

T_input = [0 0.01 0.02 0.03 0.05 0.075 0.1 0.15 0.2 0.25 0.3 0.4 0.5 0.75 1 1.5 2 3 4 5 6 7 8 9 10]; % periods corresponding to low frequency spectra

Region = 'Global'; % Regions: Taiwan, South_America, Japan, Cascadia, Alaska, Central_America&Mexico, Global

% ====== Predict Broadband Spectra ======
[BB_spectra, T] = predictBBResponseSpectra(Mw, Vs30, Rrup, Ztor, I_N, Sa_input, T_input, Region);




function [BB_spectra, T] = predictBBResponseSpectra(Mw, Vs30, Rrup, Ztor, I_N, Sa_input, T_input, Region)
    % === Period Vector ===
    T = [0 0.01 0.02 0.03 0.05 0.075 0.1 0.15 0.2 0.25 0.3 0.4 0.5 0.75 1 1.5 2 3 4 5 6 7 8 9 10];
    T_long = T(15:25);  % Long-period range
    short_T = T(1:14);  % Short-period range

    % === One-hot encode event type ===
    if I_N == 0
        I_N_encoded = [1, 0];
    else
        I_N_encoded = [0, 1];
    end

    % === Load normalization parameters ===
    load normalization_parameters.mat

    % === Normalize constant features ===
    constant_features = [Mw, Rrup, Ztor, Vs30, I_N_encoded];
    feature_names = {'Mw', 'Rrup', 'Ztor', 'Vs30', 'I_N_encoded_1', 'I_N_encoded_2'};

    for i = 1:numel(feature_names)
        params = norm_params.constant_features.(feature_names{i});
        constant_features(i) = (constant_features(i) - params.min) / (params.max - params.min);
    end

    % === Interpolate and normalize long-period input spectra ===
    Sa_input = log10(Sa_input);
    Sa_interp = interp1(T_input, Sa_input, T, 'linear', 'extrap');
    cc1 = find(T>=1);
   

    long_period_spectra = Sa_interp(:,cc1);
    



    Sa_long_period = (long_period_spectra - norm_params.input_Sa.min) / ...
                     (norm_params.input_Sa.max - norm_params.input_Sa.min);

    % === Prepare input for base models ===
    input_Sa = reshape(Sa_long_period, [1, numel(T_long), 1]);
    constant_features = reshape(constant_features, [1, 1, numel(constant_features)]);
    input_data = cat(3, input_Sa, repmat(constant_features, [1, numel(T_long), 1]));
    input_data_cell = {squeeze(input_data(1, :, :))'};

% === Predictions from base models ===
% Global_model_1a.mat is LSTM based network
% Global_model_2a.mat is BiLSTM based network
% Global_model_3a.mat is GRU based network
% Global_model_3a.mat is transformer based network

    num_models = 4;
    combined_preds = zeros(numel(short_T), num_models);
    for idx = 1:num_models
        model_file = sprintf('Global_model_%da.mat', idx);
        load(model_file, 'net');
        combined_preds(:, idx) = predict(net, input_data_cell)';
    end

    % === Predict using selected regional meta model ===
    meta_input = combined_preds(:)';  % Size 1x56

    if strcmpi(Region, 'Taiwan')
        load Model_taiwan.mat metaModel_taiwan
        meta_pred = metaModel_taiwan(meta_input')';
    elseif strcmpi(Region, 'South_America')
        load Model_SA.mat metaModel_SA
        meta_pred = metaModel_SA(meta_input')';
    elseif strcmpi(Region, 'Japan')
        load Model_japan.mat metaModel_japan
        meta_pred = metaModel_japan(meta_input')';
    elseif strcmpi(Region, 'Cascadia')
        load Model_cascadia.mat metaModel_cascadia
        meta_pred = metaModel_cascadia(meta_input')';
    elseif strcmpi(Region, 'Alaska')
        load Model_alaska.mat metaModel_alaska
        meta_pred = metaModel_alaska(meta_input')';
    elseif strcmpi(Region, 'Central_America&Mexico')
        load Model_CAM.mat metaModel_CAM
        meta_pred = metaModel_CAM(meta_input')';
    elseif strcmpi(Region, 'Global')
        load Model_global.mat metaModel_global
        meta_pred = metaModel_global(meta_input')';
    else
        error('Region name not recognized. Please check spelling.');
    end

    % === Denormalize and combine ===
    meta_pred = meta_pred * (norm_params.target_G.max - norm_params.target_G.min) + norm_params.target_G.min;
    short_period_spectra = 10.^meta_pred;
    long_period_spectra = 10.^long_period_spectra;
    BB_spectra = [short_period_spectra, long_period_spectra];

    % === Optional: Plot Broadband Spectra ===
    figure;
    loglog(T, BB_spectra, 'LineWidth', 1.5);
    xlabel('Period (s)');
    ylabel('Spectral Acceleration (g)');
    title(['Broadband Response Spectrum - ' strrep(Region, '_', ' ')]);
    grid on;
    legend('Broadband Spectra', 'Location', 'best');
end    