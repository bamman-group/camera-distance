
.file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
.here <- if (length(.file_arg)) dirname(normalizePath(sub("^--file=", "", .file_arg[1]))) else getwd()
source(file.path(.here, "common.R"))

MIDDLE_LEVELS <- unname(CATEGORY_LABELS[c("mcu", "m", "ml", "l")])
POPULAR_COLOR <- COLLECTION_COLORS[["popular"]]

plot_middle_distances <- function(df) {
  sub <- only_distances(df, MIDDLE_LEVELS)
  ggplot(sub, aes(x = year, y = mean)) +
    geom_line(color = POPULAR_COLOR) +
    geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.2, fill = POPULAR_COLOR, color = NA) +
    # 2x2 grid gives each time series a wider aspect ratio than a single row
    facet_wrap(~category, nrow = 2, ncol = 2, axes = "all_x", scales = "fixed") +
    # labelled ticks every 10 years, unlabelled ticks every 5 years
    scale_x_continuous(breaks = scales::breaks_width(10),
                       minor_breaks = scales::breaks_width(5),
                       guide = guide_axis(minor.ticks = TRUE),
                       expand = expansion(mult = 0.01)) +
    scale_y_continuous(labels = label_percent()) +
    labs(x = NULL, y = "Prevalence (%)") +
    theme_shot_distance(strip.text = element_text(size = 18),
                        panel.spacing.x = unit(2, "lines"),
                        # theme_minimal() hides ticks; show them on x (minor = 5-year)
                        axis.ticks.x = element_line(colour = "black", linewidth = 0.4),
                        axis.ticks.length.x = unit(6, "pt"),
                        axis.minor.ticks.length.x = rel(0.5))
}

main <- function() {
  with_intermediate("middle_distances_popular_by_year.csv", function(df) {
    save_figure(plot_middle_distances(df),
                figure_path("popular_middle_distances.png"), 18, 9)
  })
}

main()
