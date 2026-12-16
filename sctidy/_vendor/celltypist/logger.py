import logging
logger = logging.getLogger(__name__)  # scTidy: no logging.basicConfig at import
logger.addHandler(logging.NullHandler())  # scTidy: library logger, silent unless configured

set_level = logger.setLevel
info = logger.info
warn = logger.warning
error = logger.error
debug = logger.debug
