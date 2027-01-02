"""The workshop of the GLASS router: the rows it learns on, its candidates, what was possible, other settings, and PR 48's arbiter once more.

    from cascade_workbench.stage2.desk import Desk

    desk = Desk(run)                               # an opened replay.Replay of GLASS
    one = desk.study(0)                            # the router of fold 0 with its rows, all of it checked
    desk.generated(one, "pass2").candidates        # how every candidate came about, and why it was refused
    trial = desk.trial(one, configuration)         # another setting: review(), look() without the solver, run(confirm=...) with it

``notebooks/glass_stage2.ipynb`` walks through it, and ``python -m cascade_workbench stage2 --help`` has the commands.

==================  ===================================================================================================================
``populations``     a router with the rows of its two passes, and every check behind them. Rows of two systems are never mixed
``generation``      the candidates of a search, made again by PR 37's generator, with the reason of every refusal
``frontier``        the whole language of rules, every set of up to three of them, and what a finished search proves
``trials``          another setting: what it touches, what is settled, and what comes out
``work``            the searches themselves, each in a process of its own, and the results that the solver has given
``desk``            all of it for one opened run
``interplay``       what a more careful Pass 1 leaves for Pass 2
``archive``         PR 48's records and its extraction, found and checked by their digests
``replays``         a recorded arbiter of PR 48 made again, line by line
``agreement``       a router that was fitted again beside the sealed one
``exhibits``        tables and figures of all this
``command``         the terminal
==================  ===================================================================================================================

**Nothing here fits a model.** The solver starts only with a code from a review. A real fit is an experiment (``Experiment.run(stage="router")``) with a
confirmation of its own. No label of an outer row is read, and no setting is adopted, ranked or combined with another one."""
