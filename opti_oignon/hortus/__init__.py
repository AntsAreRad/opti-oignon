"""The garden around the componion: its sky, its ground and what lives there.

The garden is computed by the native engine alone (``rust/hortus``, reached through ``engine.call``); only its sky has a
Python reference (``sky``), because the componion drinks from it too. Nothing is imported here.
"""

checkpoint_before_apply = True
