from design import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def plot(fig,f):
 for ext in ['png','pdf']:fig.savefig(str(f)+'.'+ext,dpi=600,bbox_inches='tight')
 plt.close(fig)
