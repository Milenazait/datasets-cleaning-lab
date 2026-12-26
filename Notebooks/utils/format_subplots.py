def format_subplots(fig, axes, titles, suptitle='', ylabel=''):
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, pad=12, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel(ylabel)
    fig.suptitle(
        suptitle,
        fontsize=17,
        fontweight='bold',
        y=1.03,
        color="#B92F2F"
    )
