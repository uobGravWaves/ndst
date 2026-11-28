%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% MATLAB reference outputs of nph_ndst.m, for the Python regression tests
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%Runs the ORIGINAL nph_ndst.m (MatlabFunctions/Personal/STransform) on a fixed set of
%inputs and saves inputs, call arguments and outputs to
%   <LocalDataDir>/corwin/tests/nph_ndst_reference.mat
%which test_nph_ndst_regression.py uses to check the faithful Python port nph_ndst.py,
%and make_ndstockwell_reference.py uses as the input set for the v2 reference.
%
%Cases (Cases{i}, one struct each):
%   synth_*   60 random 1-4-D synthetic cases, fixed seed: wave packets + noise + offset;
%             all-zero, single-precision, singleton-dimension and column-vector inputs;
%             guided (scalar), N x M and cell scales; 'full', 'noboost', 'nozeromean',
%             min/maxwavelengths. Sizes are kept small so 'full' outputs stay small.
%   limb_*    first 25 usable HIRDLS and SABER profiles of 2007-01-01, set up as in
%             gwanalyse_limb (running-mean detrend over 15 levels, 20 zeros padding each
%             end, scales 1:NLev/2, c = 1), alternately without and with
%             min/maxwavelengths [4 30] km.
%   airs_*    AIRS 3-D granule 121 of 2007-01-01, 20-60 km, crudely detrended (minus the
%             cross-track mean: test purposes only): 3-D guided 1000 scales, c 0.25, as
%             gwanalyse_airs_3d; 2-D guided 1000 at level 7 for granules 1 and 121; and
%             2-D 'full' with cell scales {-3:3,1:3} for granule 1.
%Real-data cases are skipped (with a message) if the data are not found.
%
%Case fields: Name, IN, INSize, Fmt ('numeric' or 'cell'), Scales (numeric) or
%NCell + S1..SN (cell), PS, C, Opts (cell of strings) + NOpts, MinWL, MaxWL (empty if
%not used), Err (MATLAB error message, '' if none), Out (the nph_ndst output struct).
%Also saved: Info (MATLAB version, date, host, path, date and MD5 of nph_ndst.m).
%
%How to run (takes about a minute; needs ~/Code/MatlabFunctions):
%   run('<full path>/make_nph_ndst_reference.m')
%It refuses to overwrite an existing reference file: rename or delete the old one first.
%After making a new MATLAB reference, also remake the v2 reference
%(make_ndstockwell_reference.py), since it uses these inputs.
%
%Corwin Wright, c.wright@bath.ac.uk, and Claude, 2026/11/24
%
%change log:
%  2026/11/24 [Claude] created
%  2026/11/28 [Claude] comments: nph_ndst_v2 renamed ndstockwell
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% paths
addpath(genpath(fullfile(getenv('HOME'),'Code','MatlabFunctions')))
if ~exist('RefFile','var'); RefFile = fullfile(LocalDataDir,'corwin','tests','nph_ndst_reference.mat'); end   %can be set before running
if exist(RefFile,'file'); error('%s exists: rename or delete it first', RefFile); end
Src = which('nph_ndst');
fprintf('nph_ndst reference, %s, MATLAB %s\nusing %s\n', datestr(now), version, Src);

Md = java.security.MessageDigest.getInstance('MD5');
Fid = fopen(Src,'r'); Bytes = fread(Fid,Inf,'*uint8'); fclose(Fid);
Md5 = lower(reshape(dec2hex(typecast(Md.digest(Bytes),'uint8'))',1,[]));
Dir = dir(Src);
[~,Host] = system('hostname');
Info = struct('MatlabVersion',version,'Made',datestr(now),'Host',strtrim(Host), ...
              'Source',Src,'SourceDate',Dir.date,'SourceMD5',Md5);

Cases = {};

%% synthetic cases
rng(20261124);
for iCase = 1:60
  Type = randsample(1:4, 1, true, [0.3 0.3 0.3 0.1]);
  switch Type
    case 1; Sz = randi([8 200]);
    case 2; Sz = randi([6 60],1,2);
    case 3; Sz = randi([5 16],1,3);
    case 4; Sz = randi([4 8],1,4);
  end
  %signal: 1-3 plane waves in Gaussian envelopes + noise + offset
  Grid = cell(1,Type); Vec = arrayfun(@(n) 0:n-1, Sz, 'UniformOutput', false);
  if Type == 1; Grid{1} = Vec{1}; else; [Grid{:}] = ndgrid(Vec{:}); end
  IN = zeros(size(Grid{1}));
  for w = 1:randi(3)
    Ph = 2*pi*rand; Env = 1;
    for k = 1:Type
      Ph  = Ph + 2*pi*Grid{k}/(randi([3 max(4,Sz(k))])*sign(randn));
      Env = Env .* exp(-((Grid{k}-rand*Sz(k))/(Sz(k)*(0.2+rand))).^2);
    end
    IN = IN + (0.5+3*rand) * Env .* cos(Ph);
  end
  IN = IN + 0.3*randn(size(IN)) + 5*randn;
  %special inputs
  r = rand;
  if r < 0.05; IN = zeros(size(IN)); end                          %all zeros
  if r >= 0.05 && r < 0.15; IN = single(IN); end                  %single precision input
  if Type > 1 && rand < 0.1; IN = reshape(IN, [Sz(1) 1 Sz(2:end)]); end   %singleton dimension to squeeze
  if Type == 1 && rand < 0.5; IN = IN(:); end                     %column vector

  %scales format
  Half = max(floor(Sz/2) - 1, 1);
  if Type == 1; Fmt = randsample({'vector','cell'},1); else; Fmt = randsample({'scalar','vector','cell'},1); end
  Fmt = Fmt{1};
  switch Fmt
    case 'scalar'
      Sc = randi([1 300]); M = Sc;
    case 'vector'
      M = randi([2 40]);
      Sc = zeros(Type, M);
      for k = 1:Type; Sc(k,:) = randi([-Half(k) Half(k)], 1, M); end
      if Type == 1; Sc = abs(Sc); end
      if rand < 0.3; Sc = Sc + 0.5*(rand(size(Sc)) < 0.2); end    %some non-integer scales
    case 'cell'
      MaxPer = max(2, floor(200^(1/Type)));
      Sc = cell(1,Type);
      for k = 1:Type
        Sc{k} = randi([-Half(k) Half(k)], 1, randi([1 MaxPer]));
        if k == Type || Type == 1; Sc{k} = abs(Sc{k}); end
        if rand < 0.2; Sc{k} = [Sc{k} 0 1.7 -2.5]; end           %zeros, non-integers, duplicates
        if Type == 1; Sc{k}(Sc{k} > Sz(1)-1) = []; end
        if all(fix(Sc{k}) == 0); Sc{k} = [Sc{k} 1]; end
      end
      M = prod(cellfun(@numel, Sc));
  end
  PS = 0.5 + 20*rand(1,Type);
  C  = 0.1 + 0.9*rand(1,Type);
  Opts = {};
  if rand < 0.3; Opts{end+1} = 'noboost'; end
  if rand < 0.3; Opts{end+1} = 'nozeromean'; end
  if ~strcmp(Fmt,'scalar') && numel(IN)*M <= 2e5 && rand < 0.4; Opts{end+1} = 'full'; end   %keep 'full' outputs small
  MinWL = []; MaxWL = [];
  if ~strcmp(Fmt,'cell') && rand < 0.4
    L = Sz .* PS;
    MinWL = L .* rand(1,Type) * 0.2;  MaxWL = L .* (0.3 + rand(1,Type));
  end
  Cases{end+1} = run_case(sprintf('synth_%02d',iCase), IN, Sc, PS, C, Opts, MinWL, MaxWL); %#ok<SAGROW>
end
fprintf('%s synthetic: %d cases\n', datestr(now,'HH:MM:SS'), numel(Cases));

%% limb profiles, 2007-01-01, set up as in gwanalyse_limb
d = datenum(2007,1,1);
for Inst = {'HIRDLS','SABER'}
  try
    D = get_limbsounders(d, Inst{1}, 'Verbose', false);
  catch Err
    fprintf('%s skipped: %s\n', Inst{1}, Err.message); continue
  end
  NLev = size(D.Temp,2); Scales = 1:floor(NLev/2); n = 0;
  for iP = 1:size(D.Temp,1)
    T  = D.Temp(iP,:);
    Tp = T - movmean(T, 15, 'omitnan');  Tp(isnan(Tp)) = 0;
    if numel(find(abs(Tp) > 0)) < 5; continue; end                %as gwanalyse_limb: skip near-empty profiles
    Tp = [zeros(1,20) Tp zeros(1,20)];
    dz = mean(diff(D.Alt(iP,:)), 'omitnan');
    if mod(n,2) == 0; MinWL = []; MaxWL = []; else; MinWL = 4; MaxWL = 30; end
    n = n + 1;
    Cases{end+1} = run_case(sprintf('limb_%s_%03d',Inst{1},iP), Tp, Scales, dz, 1, {}, MinWL, MaxWL); %#ok<SAGROW>
    if n == 25; break; end
  end
  fprintf('%s %s: %d profiles\n', datestr(now,'HH:MM:SS'), Inst{1}, n);
end

%% AIRS 3-D, 2007-01-01
File = fullfile(LocalDataDir,'AIRS','3d_airs','2007','airs_2007d001.nc');
if ~exist(File,'file')
  fprintf('AIRS skipped: %s not found\n', File);
else
  Z = ncread(File,'ret_z');
  ZIdx = find(Z >= 20 & Z <= 60);                                 %regular 3 km levels
  for g = [1 121]
    T = ncread(File,'ret_temp',[1 1 1 g],[Inf Inf Inf 1]);        %ALTITUDE x ACROSS x ALONG
    T = permute(double(T(ZIdx,:,:)),[2 3 1]);                     %ACROSS x ALONG x ALTITUDE
    Tp = T - mean(T,1,'omitnan');  Tp(isnan(Tp)) = 0;             %crude detrend, test purposes only
    if g == 121
      Cases{end+1} = run_case(sprintf('airs_g%03d_3d',g), Tp, 1000, [13.5 18 3], [0.25 0.25 0.25], {}, [], []); %#ok<SAGROW>
    end
    Cases{end+1} = run_case(sprintf('airs_g%03d_2d',g), Tp(:,:,7), 1000, [13.5 18], [0.25 0.25], {}, [], []); %#ok<SAGROW>
    if g == 1
      Cases{end+1} = run_case(sprintf('airs_g%03d_2dfull',g), Tp(:,:,7), {-3:3,1:3}, [13.5 18], [0.25 0.25], {'full'}, [], []); %#ok<SAGROW>
    end
  end
  fprintf('%s AIRS done\n', datestr(now,'HH:MM:SS'));
end

%% save
save(RefFile, 'Cases', 'Info', '-v7');
Dir = dir(RefFile);
fprintf('%d cases saved to %s (%.1f MB)\n', numel(Cases), RefFile, Dir.bytes/1e6);
clear Cases Info

%% local functions
function S = run_case(Name, IN, Sc, PS, C, Opts, MinWL, MaxWL)
  Args = [{Sc, PS, C}, Opts];
  if ~isempty(MinWL); Args = [Args, {'minwavelengths', MinWL, 'maxwavelengths', MaxWL}]; end
  Err = '';
  try
    [~, Out] = evalc('nph_ndst(IN, Args{:})');                    %evalc: keep warnings out of the log
  catch E
    Out = struct(); Err = E.message;
  end
  S = struct('Name',Name,'IN',IN,'INSize',size(IN),'PS',PS,'C',C,'MinWL',MinWL,'MaxWL',MaxWL,'Err',Err);
  S.Opts = Opts; S.NOpts = numel(Opts);
  if iscell(Sc)
    S.Fmt = 'cell'; S.NCell = numel(Sc);
    for k = 1:numel(Sc); S.(sprintf('S%d',k)) = Sc{k}; end
  else
    S.Fmt = 'numeric'; S.Scales = Sc;
  end
  S.Out = Out;
end
