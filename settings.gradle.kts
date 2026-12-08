pluginManagement {
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
        maven {
            // PICO Spatial SDK. Restricted to PICO's own groups so nothing else can be served from here.
            url = uri("https://artifact.bytedance.com/repository/Volcengine")
            content { includeGroupByRegex("com\\.pico\\..*") }
        }
    }
}

rootProject.name = "headroom"
include(":core")
// `-PcoreOnly` builds and tests the model core on any JVM, with no Android SDK installed.
if (!providers.gradleProperty("coreOnly").isPresent) include(":app")
