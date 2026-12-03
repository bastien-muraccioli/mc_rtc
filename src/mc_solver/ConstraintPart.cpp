/*
 * Copyright 2015-2026 CNRS-UM LIRMM, CNRS-AIST JRL
 */

#include <mc_solver/ConstraintPart.h>

#include <mc_rtc/logging.h>

namespace mc_solver
{

void ConstraintPart::load(const mc_rtc::Configuration & config)
{
  if(config.isObject())
  {
    config("enabled", enabled);
    config("priority", priority);
  }
  else
  {
    enabled = config;
  }
  if(priority < 0) { mc_rtc::log::error_and_throw("[ConstraintPart] priority must be >= 0, got {}", priority); }
}

bool ConstraintPart::load(const mc_rtc::Configuration & config, const std::string & name)
{
  if(!config.has(name)) { return false; }
  load(config(name));
  return true;
}

} // namespace mc_solver
