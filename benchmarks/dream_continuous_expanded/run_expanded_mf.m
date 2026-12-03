function run_expanded_mf
here=fileparts(mfilename('fullpath')); addpath(fullfile(here,'..','..','matlab'));
runpath=getenv('DOSY_RUN'); if isempty(runpath), runpath=fullfile(here,'run'); end
f=fopen(fullfile(runpath,'continuous_inputs.bin'),'r','ieee-le'); assert(f>=0); c=onCleanup(@()fclose(f));
b=linspace(0,.8e9,30)'; D=logspace(log10(.05e-9),log10(14e-9),256)'; snrs=[30,80,200,500];
[~,ord]=sort(b); val=false(30,1); val(ord(3:4:end-1))=true;
id=find(~val,4,'first'); assert(isequal(id(:),[1;2;4;5]));
od=fullfile(runpath,'dot_expanded_mf'); if ~isfolder(od), mkdir(od); end
for i=0:767
  Y=fread(f,[30,96],'double=>double'); assert(isequal(size(Y),[30,96]));
  dst=fullfile(od,sprintf('mf%03d.mat',i)); if isfile(dst), continue; end
  sigma=1/snrs(mod(floor(i/4),4)+1); keep=mean(Y(id,:),1)>2*sigma;
  X=zeros(256,96); j=struct;
  t=tic;
  try
    if ~any(keep), error('DOSY:EmptyMask','No active channels'); end
    opts=struct('r_max',4,'sigma',sigma,'validation_rows',val);
    [xx,Dout,h]=TRAIn_DOSY_MF_Signed(Y(:,keep),b,D,opts);
    assert(all(isfinite(xx),'all')&&all(xx>=0,'all')&&isequal(D,Dout(:)));
    X(:,keep)=xx;
    j=struct('case',i,'rank',h.selected_rank,'active_rank',h.active_rank,'status',h.status,'num',h.numerical_converged,'compat',h.model_compatible,'success',h.success,'exit_reason',h.exit_reason,'masked',nnz(~keep),'cap2_rank',NaN,'cap2_status','');
    if i<256 && mod(i,16)==4
      opts.r_max=2; [~,~,ab]=TRAIn_DOSY_MF_Signed(Y(:,keep),b,D,opts);
      j.cap2_rank=ab.selected_rank; j.cap2_status=ab.status;
    end
  catch e
    j=struct('case',i,'error',e.message);
  end
  j.seconds=toc(t); X=sparse(X);
  tfile=[dst,'.tmp']; save(tfile,'X','D','j','-v7'); movefile(tfile,dst);
  if mod(i+1,16)==0, fprintf('MF_CASES=%d/768\n',i+1); end
end
assert(isempty(fread(f,1))); disp('MF_EXPANDED_COMPLETE');
end
