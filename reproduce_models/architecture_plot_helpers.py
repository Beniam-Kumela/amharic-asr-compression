"""Plot archived architecture CSVs without a torch dependency."""
import numpy as np

def make_plots(out,arch,comp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    labels=['606M','303M']; colors=['#64748b','#007f78']
    fig,axs=plt.subplots(3,1,figsize=(7,6.5),sharex=True,layout='constrained')
    for label,color in zip(labels,colors):
        r=[x for x in arch if x['model']==label]; i=[x['layer'] for x in r]
        axs[0].plot(i,[x['ffn1_width'] for x in r],'-o',ms=2.5,color=color,label=label+' FFN1')
        axs[0].plot(i,[x['ffn2_width'] for x in r],'--s',ms=2.5,color=color,label=label+' FFN2')
        axs[1].plot(i,[x['heads'] for x in r],'-o',ms=2.5,color=color,label=label)
        axs[2].step(i,[x['conv_retained'] for x in r],where='mid',color=color,label=label)
    axs[0].set_ylabel('FFN width');axs[0].legend(ncol=2,fontsize=8)
    axs[1].set_ylabel('Attention heads');axs[1].legend()
    axs[2].set_ylabel('Conv. retained');axs[2].set_yticks([0,1]);axs[2].set_xlabel('Encoder layer');axs[2].set_xticks(range(1,25,2))
    for ax in axs: ax.grid(alpha=.18)
    for ext in ('pdf','png'):fig.savefig(out/f'architecture.{ext}',dpi=220)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained'); x=np.arange(len(comp)); w=.38
    ax.bar(x-w/2,[r['original_params']/1e6 for r in comp],w,label='606M',color=colors[0]);ax.bar(x+w/2,[r['pruned_params']/1e6 for r in comp],w,label='303M',color=colors[1]);ax.set_xticks(x,[r['component'].replace('_',' ') for r in comp],rotation=35,ha='right');ax.set_ylabel('Parameters (millions)');ax.legend();ax.grid(axis='y',alpha=.18)
    for ext in ('pdf','png'):fig.savefig(out/f'parameter_components.{ext}',dpi=220)
    plt.close(fig)
