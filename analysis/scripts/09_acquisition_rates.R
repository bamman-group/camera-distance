
.file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
.here <- if (length(.file_arg)) dirname(normalizePath(sub("^--file=", "", .file_arg[1]))) else getwd()
source(file.path(.here, "common.R"))

# Input: acquisition_by_decade.csv from 09_acquisition_rates.py, one row per decade
# with <collection>_acquired, <collection>_listed and <collection>_rate columns.
#   popular   places in each year's top 50 at the box office (a film in the
#             top 50 in several years counts in each), by decade of list year
#   prestige  award-nominated films and AFI / BFI / NYT list films, by decade
#             of release
#   indie     all films in the Directory of World Cinema: American Independent,
#             by decade of release
# Each bar is labelled "acquired / listed" so small decades are visible as such.

SOURCE_SWITCH_DECADE <- 1980  # popular: Variety lists before, Box Office Mojo after

# Same decade minimum as all_distances_by_decade.png in 01_temporal_trends.R
# (n_movies > 10, where n_movies counts films in the collection, i.e. acquired),
# so these plots cover the same decades as the subcollection comparison.
DECADE_MIN_MOVIES <- 10

collection_decades <- function(wide, collection) {
  df <- data.frame(
    decade = wide$decade,
    acquired = wide[[paste0(collection, "_acquired")]],
    listed = wide[[paste0(collection, "_listed")]]
  )
  df <- df[df$listed > 0, ]
  dropped <- df[df$acquired <= DECADE_MIN_MOVIES, ]
  if (nrow(dropped)) {
    message(sprintf("%s: dropped %d decade(s) with %d or fewer acquired movies: %s",
                    collection, nrow(dropped), DECADE_MIN_MOVIES,
                    paste0(dropped$decade, "s (", dropped$acquired, "/", dropped$listed, ")",
                           collapse = ", ")))
  }
  df <- df[df$acquired > DECADE_MIN_MOVIES, ]
  df$rate <- df$acquired / df$listed
  df$label <- paste0(df$decade, "s")
  df
}

# `decades` is the shared x-axis range, the same for every collection.
plot_acquisition_decade <- function(df, collection, decades) {
  color <- COLLECTION_COLORS[[collection]]

  # bars first, so the x scale is set up as discrete before any annotation
  p <- ggplot(df, aes(x = label, y = rate)) +
    geom_col(fill = color, width = 0.7)
  if (collection == "popular" && SOURCE_SWITCH_DECADE %in% decades) {
    x_switch <- match(SOURCE_SWITCH_DECADE, decades) - 0.5
    p <- p +
      annotate("segment", x = x_switch, xend = x_switch, y = 0, yend = 1.12,
               linetype = "dashed", colour = "grey60", linewidth = 0.4) +
      annotate("text", x = x_switch - 0.1, y = 1.12, hjust = 1, vjust = 1, size = 3.8,
               colour = "grey35", label = "Variety") +
      annotate("text", x = x_switch + 0.1, y = 1.12, hjust = 0, vjust = 1, size = 3.8,
               colour = "grey35", label = "Box Office Mojo")
  }
  p +
    geom_text(aes(label = paste0(acquired, "/", listed)), vjust = -0.5, size = 3.6,
              colour = "grey20") +
    scale_x_discrete(limits = paste0(decades, "s")) +
    scale_y_continuous(labels = label_percent(), breaks = seq(0, 1, 0.25),
                       limits = c(0, 1.12), expand = expansion(mult = c(0, 0.02))) +
    labs(x = NULL,
         y = "Films acquired (%)",
         title = COLLECTION_LABELS[[collection]]) +
    theme_shot_distance(plot.title = element_text(size = 16, face = "bold"),
                        panel.grid.major.x = element_blank())
}

main <- function() {
  with_intermediate("acquisition_by_decade.csv", function(wide) {
    by_collection <- lapply(setNames(COLLECTION_ORDER, COLLECTION_ORDER),
                            function(collection) collection_decades(wide, collection))
    shown <- range(unlist(lapply(by_collection, function(df) df$decade)))
    decades <- seq(shown[1], shown[2], by = 10)
    for (collection in COLLECTION_ORDER) {
      save_figure(plot_acquisition_decade(by_collection[[collection]], collection, decades),
                  figure_path(sprintf("acquisition_by_decade_%s.png", collection)), 10.5, 4)
    }
  })
}

main()
