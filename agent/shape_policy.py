"""Concise whole-target morphology guidance for v8."""

SHAPE_GUIDANCE = ('The target need not be round or spherical. Preserve CT-supported irregular, '
                  'elongated or cavitary parts; neither the star nor the current mask defines its full extent. First identify the whole star-target lesion in the TOP 200mm row, '
                  'then verify its boundary in the BOTTOM adaptive row. Do not assume the current mask contour '
                  'defines the lesion boundary. For a cavitary lesion assess its surrounding wall as well as '
                  'the dark internal cavity; the cavity inner boundary is not the whole lesion outer boundary. '
                  'Base classification on visible evidence, not on the example of cavitation.')


def install_shape_guidance(reviewer_class):
    original = reviewer_class._ask

    def ask(self, task, images, context, schema, validator, folder):
        return original(self, task + '\nMorphology guidance: ' + SHAPE_GUIDANCE,
                        images, context, schema, validator, folder)

    reviewer_class._ask = ask
