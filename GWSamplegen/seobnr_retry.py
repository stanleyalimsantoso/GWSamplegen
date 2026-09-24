from copy import deepcopy
import pyseobnr.generate_waveform as waveform


# Keep the original function.
_original_generate_modes = waveform.generate_modes_opt


def generate_modes_with_retry(*args, **kwargs):

    if kwargs.get("approximant") != "SEOBNRv5EHM":
        return _original_generate_modes(*args, **kwargs)

    original_kwargs = deepcopy(kwargs)
    settings = original_kwargs.get("settings") or {}

    # None means the normal, unchanged first attempt.
    thresholds = [None]

    if settings.get("secular_bwd_int", True):
        thresholds += [
            r for r in (15.0, 20.0)
            if r > settings.get("r_start_min", 10.0)
        ]

    for r_start_min in thresholds:

        # Restart from the original inputs on every attempt.
        attempt = deepcopy(original_kwargs)

        if r_start_min is not None:
            attempt["settings"] = dict(
                settings,
                r_start_min=r_start_min,
                secular_bwd_int=True,
            )

            print(
                f"Retrying SEOBNRv5EHM with "
                f"r_start_min = {r_start_min} M",
                flush=True,
            )

        try:
            return _original_generate_modes(*args, **attempt)

        except (ValueError, RuntimeError) as error:
            message = str(error).lower()

            initialization_error = any(
                text in message
                for text in (
                    "x_avg_computed",
                    "starting orbit-averaged frequency",
                    "initial condition",
                    "initial separation",
                    "starting separation",
                )
            )

            # Stop for unrelated errors or after the final attempt.
            if not initialization_error or r_start_min == thresholds[-1]:
                raise

            print(f"Waveform initialization failed: {error}", flush=True)


# Route subsequent waveform generation through the retry function.
waveform.generate_modes_opt = generate_modes_with_retry