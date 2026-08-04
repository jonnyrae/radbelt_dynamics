"""
radbelt1d.data_loader -- download/parse code for every external data source.
==============================================================================

One submodule per source, each providing download-with-local-cache and
parsing, nothing else (physics/analysis functions that consume the parsed
data stay in their original top-level modules, e.g. `radbelt1d.fixed_mu`,
`radbelt1d.load_rbsp`):

  * `goes`      -- real-time GOES electron flux / Kp (NOAA SWPC JSON)
  * `omni`      -- OMNI2 low-resolution hourly space-weather (NASA SPDF)
  * `rbsp_fesa` -- RBSP ECT-REPT FESA, fixed-energy (local CDFs)
  * `rbsp_fedu` -- RBSP ECT MagEIS+REPT FEDU, pitch-angle-resolved, with a
                   download-and-cache path (NASA SPDF) alongside the
                   original local-file loader

Like the individual submodules before this package existed, none of this is
re-exported at the top-level `radbelt1d` namespace -- import explicitly,
e.g. `from radbelt1d.data_loader.omni import OMNIData`.
"""
